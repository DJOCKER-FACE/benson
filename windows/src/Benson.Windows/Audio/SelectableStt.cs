using Benson.Core.Abstractions;
using Benson.Core.Audio;
using Benson.Core.Models;

namespace Benson.Windows.Audio;

/// <summary>
/// The transcription engine Benson's voice pipeline talks to. It routes to the Parakeet voice pack or to
/// Cohere Transcribe, whichever is chosen in Settings (<see cref="AppState.SttEngine"/>), so the wake/STT
/// controller, the orchestrator and the voice-pack setup all keep working with either one.
/// </summary>
public sealed class SelectableStt : IParakeetStt
{
    private readonly SherpaParakeetStt _parakeet;
    private readonly CohereTranscribeStt _cohere;
    private readonly Func<SttEngineChoice> _engine;

    public SelectableStt(SherpaParakeetStt parakeet, CohereTranscribeStt cohere, Func<SttEngineChoice> engine)
    {
        _parakeet = parakeet;
        _cohere = cohere;
        _engine = engine;
    }

    private bool UsesCohere => _engine() == SttEngineChoice.CohereTranscribe;

    public bool ParakeetModelDownloaded => _parakeet.IsModelDownloaded;
    public bool ParakeetLoadedInRam => _parakeet.IsLoadedInRam;
    public bool CohereModelDownloaded => _cohere.IsModelDownloaded;
    public bool CohereLoadedInRam => _cohere.IsLoadedInRam;
    public string? CohereLastError => string.IsNullOrWhiteSpace(_cohere.LastError) ? null : _cohere.LastError;
    public string? CohereResolvedModelPath => _cohere.ResolveModelPath();

    public bool IsModelDownloaded => UsesCohere ? _cohere.IsModelDownloaded : _parakeet.IsModelDownloaded;
    public bool IsLoadedInRam => UsesCohere ? _cohere.IsLoadedInRam : _parakeet.IsLoadedInRam;

    public ParakeetModelChoice ActiveModelChoice => _parakeet.ActiveModelChoice;
    public void SetActiveModelChoice(ParakeetModelChoice choice) => _parakeet.SetActiveModelChoice(choice);
    public bool IsModelChoiceDownloaded(ParakeetModelChoice choice) => _parakeet.IsModelChoiceDownloaded(choice);

    public Task<bool> WarmLoadIfInstalledAsync(CancellationToken ct = default) =>
        UsesCohere ? _cohere.WarmLoadIfInstalledAsync(ct) : _parakeet.WarmLoadIfInstalledAsync(ct);

    /// <summary>The voice-pack "Get Voice Pack" button and background voice-pack setup always manage Parakeet; Cohere is a file the user picks.</summary>
    public Task<bool> DownloadModelAsync(IProgress<string>? status = null, CancellationToken ct = default) =>
        _parakeet.DownloadModelAsync(status, ct);

    public void RemoveDownloadedModel() => _parakeet.RemoveDownloadedModel();

    public async Task UnloadFromMemoryAsync()
    {
        await _parakeet.UnloadFromMemoryAsync().ConfigureAwait(false);
        await _cohere.UnloadFromMemoryAsync().ConfigureAwait(false);
    }

    /// <summary>Frees the engine that is no longer selected, after Settings changes the engine or its model path.</summary>
    public async Task OnEngineChangedAsync()
    {
        if (UsesCohere) await _parakeet.UnloadFromMemoryAsync().ConfigureAwait(false);
        else await _cohere.UnloadFromMemoryAsync().ConfigureAwait(false);
    }

    public Task<HeardSpeech> TranscribeWordsAsync(short[] pcm16k, CancellationToken ct = default) =>
        UsesCohere ? _cohere.TranscribeWordsAsync(pcm16k, ct) : _parakeet.TranscribeWordsAsync(pcm16k, ct);

    public Task<string> TranscribePcm16Async(short[] pcm16k, string wakeWord = "benson", CancellationToken ct = default) =>
        UsesCohere ? _cohere.TranscribePcm16Async(pcm16k, wakeWord, ct) : _parakeet.TranscribePcm16Async(pcm16k, wakeWord, ct);

    public void Dispose()
    {
        _cohere.Dispose();
        _parakeet.Dispose();
    }
}
