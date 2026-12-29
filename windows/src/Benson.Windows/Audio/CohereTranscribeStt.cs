using System.IO;
using Benson.Core.Abstractions;
using Benson.Core.Audio;
using Benson.Core.Models;
using Benson.Core.Networking;

namespace Benson.Windows.Audio;

/// <summary>
/// Cohere Transcribe 2.0 speech-to-text through transcribe.cpp (ggml): a local GGUF model the user points to,
/// used in place of the Parakeet voice pack when <see cref="AppState.SttEngine"/> is <c>CohereTranscribe</c>.
/// - The GGUF is memory-mapped by transcribe.cpp; the runtime DLLs are downloaded once into Benson's data folder.
/// - Works on any CPU, with word timings for the wake-phrase cut.
/// </summary>
public sealed class CohereTranscribeStt : IParakeetStt
{
    private const int MinInputSamples = 3_200;
    private const string FullModelFileName = "cohere-transcribe-2.0-Q4_K_M.gguf";
    private const string NanoModelFileName = "cohere-transcribe-2.0-nano-Q4_K_M.gguf";

    private readonly Action<string>? _log;
    private readonly Func<string?> _configuredPath;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private TranscribeSession? _session;
    private string? _loadedPath;
    private volatile bool _loaded;
    private string? _lastError;
    private string? _lastLoggedError;
    private bool _disposed;

    public CohereTranscribeStt(Action<string>? log = null, Func<string?>? configuredModelPath = null)
    {
        _log = log;
        _configuredPath = configuredModelPath ?? (() => SettingsStore.Load().CohereModelPath);
    }

    /// <summary>The model picked in Settings, or the first known file on disk when none was picked.</summary>
    public string? ResolveModelPath()
    {
        string configured = (_configuredPath() ?? string.Empty).Trim();
        if (configured.Length > 0)
            return File.Exists(configured) && new FileInfo(configured).Length > 0 ? configured : null;
        foreach (string candidate in DefaultCandidates())
        {
            try
            {
                var fi = new FileInfo(candidate);
                if (fi.Exists && fi.Length > 0) return candidate;
            }
            catch { }
        }
        return null;
    }

    private static IEnumerable<string> DefaultCandidates()
    {
        yield return Path.Combine(BensonPaths.ModelsDirectory, FullModelFileName);
        yield return Path.Combine(BensonPaths.ModelsDirectory, NanoModelFileName);
        string local = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        if (!string.IsNullOrEmpty(local))
        {
            string whisperModels = Path.Combine(local, "com.superwhisper.app", "models");
            yield return Path.Combine(whisperModels, FullModelFileName);
            yield return Path.Combine(whisperModels, NanoModelFileName);
        }
    }

    public bool IsModelDownloaded => ResolveModelPath() is not null;

    public bool IsLoadedInRam => _loaded && !_disposed;

    /// <summary>Why the last load or transcription failed, or null.</summary>
    public string? LastError => _lastError;

    public async Task<bool> WarmLoadIfInstalledAsync(CancellationToken ct = default)
    {
        string? path = ResolveModelPath();
        if (path is null)
        {
            _lastError = "No Cohere Transcribe GGUF found. Choose cohere-transcribe-2.0-Q4_K_M.gguf in Settings.";
            return false;
        }
        try
        {
            await _gate.WaitAsync(ct).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            return false;
        }
        try
        {
            if (_disposed) return false;
            if (_session is not null && string.Equals(_loadedPath, path, StringComparison.OrdinalIgnoreCase))
                return true;
            DisposeSessionLocked();

            string? runtimeDir = await TranscribeRuntime.EnsureInstalledAsync(_log, ct).ConfigureAwait(false);
            if (runtimeDir is null)
            {
                _lastError = TranscribeRuntime.LastError ?? "The transcribe.cpp runtime is not installed.";
                return false;
            }
            if (!TranscribeRuntime.TryLoad(runtimeDir, out string? loadError))
            {
                _lastError = loadError ?? "transcribe.dll could not be loaded.";
                return false;
            }

            int threads = Math.Clamp(Environment.ProcessorCount * 3 / 4, 2, 12);
            _session = await Task.Run(() => TranscribeSession.Open(path, threads), ct).ConfigureAwait(false);
            _loadedPath = path;
            _loaded = true;
            _lastError = null;
            _log?.Invoke($"Cohere Transcribe loaded: {Path.GetFileName(path)} ({_session.Backend}, {threads} threads, $0 offline)");
            // On Vulkan the first decode compiles the pipelines and can take several seconds. Do that now, while the
            // session warms up (the user is still saying the wake word), so the first real command is not delayed.
            try
            {
                await Task.Run(() => _session.Run(new float[8_000], ct), ct).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                return false;
            }
            catch (Exception ex)
            {
                LogErrorOnce("Cohere Transcribe warm-up failed: " + ex.Message, ex);
            }
            return true;
        }
        catch (OperationCanceledException)
        {
            return false;
        }
        catch (Exception ex)
        {
            DisposeSessionLocked();
            _lastError = "Cohere Transcribe could not load: " + ex.Message;
            LogErrorOnce(_lastError, ex);
            return false;
        }
        finally
        {
            _gate.Release();
        }
    }

    public async Task<HeardSpeech> TranscribeWordsAsync(short[] pcm16k, CancellationToken ct = default)
    {
        if (pcm16k is null || pcm16k.Length < MinInputSamples) return HeardSpeech.Nothing;
        if (ResolveModelPath() is null) return HeardSpeech.Nothing;
        if (!await WarmLoadIfInstalledAsync(ct).ConfigureAwait(false)) return HeardSpeech.Nothing;

        try
        {
            await _gate.WaitAsync(ct).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            return HeardSpeech.Nothing;
        }
        try
        {
            if (_disposed || _session is null) return HeardSpeech.Nothing;
            float[] samples = ToFloat(pcm16k);
            var (text, words) = await Task.Run(() => _session.Run(samples, ct), ct).ConfigureAwait(false);
            string clean = CloudSttClient.CleanCloudTranscript(text ?? string.Empty, string.Empty).Trim();
            if (clean.Length == 0) return HeardSpeech.Nothing;
            _lastError = null;
            _lastLoggedError = null;
            var recognized = words.Count == 0
                ? Array.Empty<RecognizedWord>()
                : words.Where(w => w.Text.Length > 0 && w.End >= w.Start)
                        .Select(w => new RecognizedWord(w.Text, w.Start, w.End))
                        .ToArray();
            return new HeardSpeech(clean, recognized);
        }
        catch (OperationCanceledException)
        {
            return HeardSpeech.Nothing;
        }
        catch (Exception ex)
        {
            _lastError = "Cohere Transcribe decode failed: " + ex.Message;
            LogErrorOnce(_lastError, ex);
            return HeardSpeech.Nothing;
        }
        finally
        {
            _gate.Release();
        }
    }

    public async Task<string> TranscribePcm16Async(short[] pcm16k, string wakeWord = "benson", CancellationToken ct = default) =>
        CloudSttClient.CleanCloudTranscript((await TranscribeWordsAsync(pcm16k, ct).ConfigureAwait(false)).Text, wakeWord);

    public Task<bool> DownloadModelAsync(IProgress<string>? status = null, CancellationToken ct = default)
    {
        status?.Report("Cohere Transcribe uses a GGUF file you point to in Settings; there is nothing to download from Benson.");
        return Task.FromResult(false);
    }

    public void RemoveDownloadedModel()
    {
        // The GGUF belongs to the user (it may be shared with another app), so Benson never deletes it.
    }

    public async Task UnloadFromMemoryAsync()
    {
        try
        {
            await _gate.WaitAsync().ConfigureAwait(false);
        }
        catch (ObjectDisposedException)
        {
            return;
        }
        try
        {
            DisposeSessionLocked();
        }
        finally
        {
            _gate.Release();
        }
    }

    private void DisposeSessionLocked()
    {
        _loaded = false;
        _loadedPath = null;
        var session = _session;
        _session = null;
        if (session is not null)
        {
            try { session.Dispose(); } catch { }
        }
    }

    private static float[] ToFloat(short[] pcm)
    {
        var samples = new float[pcm.Length];
        for (int i = 0; i < pcm.Length; i++) samples[i] = pcm[i] / 32768f;
        return samples;
    }

    private void LogErrorOnce(string message, Exception ex)
    {
        if (string.Equals(_lastLoggedError, message, StringComparison.Ordinal)) return;
        _lastLoggedError = message;
        _log?.Invoke(message);
        _ = ex;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try
        {
            _gate.Wait();
            try { DisposeSessionLocked(); } finally { _gate.Release(); }
        }
        catch { }
        _gate.Dispose();
    }
}
