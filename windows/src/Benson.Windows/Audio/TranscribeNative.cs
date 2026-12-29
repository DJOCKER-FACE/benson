using System.Formats.Tar;
using System.IO.Compression;
using System.Net;
using System.Net.Http;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Benson.Core.Models;

namespace Benson.Windows.Audio;

/// <summary>
/// P/Invoke surface and on-demand installer for transcribe.cpp v0.6.0 (MIT, https://github.com/handy-computer/transcribe.cpp),
/// the ggml speech-to-text runtime that runs Cohere Transcribe 2.0 GGUF models on the CPU. The native bundle is
/// extracted once into <see cref="BensonPaths.TranscribeRuntimeDirectory"/>; its version and ABI hash are pinned.
/// </summary>
internal static class TranscribeNative
{
    public const string RuntimeVersion = "0.6.0";
    public const string HeaderHash = "bbf5386cbd965136";
    public const string ArchiveUrl = "https://github.com/handy-computer/transcribe.cpp/releases/download/v0.6.0/transcribe-native-0.6.0-windows-x86_64-cpu-vulkan.tar.gz";
    public const string ArchiveSha256 = "d30604227513b5b6545544940806379b5d4e2349efd47265d4db6611cdab453f";

    public const int Ok = 0;
    public const int ErrorUnsupportedTimestamps = 12;
    public const int ErrorAborted = 13;
    public const int BackendAuto = 0;
    public const int BackendCpu = 1;
    public const int BackendVulkan = 3;
    public const uint BackendMaskCpu = 0x1;
    public const uint BackendMaskVulkan = 0x4;
    public const int TimestampsNone = 0;
    public const int TimestampsWord = 3;

    private const int AbiModelLoadParams = 0;
    private const int AbiSessionParams = 1;
    private const int AbiRunParams = 2;
    private const int AbiWord = 7;
    private const int AbiDeviceInfo = 13;
    private const int AbiBackendInitParams = 15;

    [StructLayout(LayoutKind.Sequential)]
    public struct BackendInitParams
    {
        public ulong StructSize;
        public IntPtr ArtifactDirectory;
        public uint AllowedBackends;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct ModelLoadParams
    {
        public ulong StructSize;
        public int Backend;
        public IntPtr Device;
        public byte NoMmap;
        public byte MetadataOnly;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct SessionParams
    {
        public ulong StructSize;
        public int Threads;
        public int KvType;
        public int Context;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct RunParams
    {
        public ulong StructSize;
        public int Task;
        public int Timestamps;
        public int Pnc;
        public int Itn;
        public int Diarize;
        public IntPtr Language;
        public IntPtr TargetLanguage;
        public byte KeepSpecialTags;
        public IntPtr Family;
        public int SpeculativeDrafts;
        public IntPtr Vocabulary;
        public int VocabularyCount;
        public IntPtr Prompt;
        public IntPtr Prefix;
        public int TranscriptStyle;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct Word
    {
        public ulong StructSize;
        public long StartMs;
        public long EndMs;
        public int SegmentIndex;
        public int FirstToken;
        public int TokenCount;
        public IntPtr Text;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct DeviceInfo
    {
        public ulong StructSize;
        public IntPtr Name;
        public IntPtr Description;
        public IntPtr Kind;
        public IntPtr DeviceId;
        public ulong MemoryTotal;
        public ulong MemoryFree;
        public int DeviceType;
        public IntPtr DeviceUuid;
    }

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public delegate byte AbortCallback(IntPtr userData);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr transcribe_version();

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr transcribe_status_string(int status);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern nuint transcribe_abi_struct_size(int which);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern void transcribe_backend_init_params_init(ref BackendInitParams parameters);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern int transcribe_init_backends_ex(ref BackendInitParams parameters);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern int transcribe_device_count();

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr transcribe_device_get(int index);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern void transcribe_device_info_init(ref DeviceInfo info);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern int transcribe_device_get_info(IntPtr device, ref DeviceInfo info);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr transcribe_model_backend(IntPtr model);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern void transcribe_model_load_params_init(ref ModelLoadParams parameters);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern int transcribe_model_load_file(byte[] utf8Path, ref ModelLoadParams parameters, out IntPtr model);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern void transcribe_model_free(IntPtr model);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern void transcribe_session_params_init(ref SessionParams parameters);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern int transcribe_session_init(IntPtr model, ref SessionParams parameters, out IntPtr session);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern void transcribe_session_free(IntPtr session);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern void transcribe_set_abort_callback(IntPtr session, AbortCallback? callback, IntPtr userData);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern void transcribe_run_params_init(ref RunParams parameters);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern int transcribe_run(IntPtr session, IntPtr samples, int sampleCount, ref RunParams parameters);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr transcribe_full_text(IntPtr session);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern int transcribe_n_words(IntPtr session);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern void transcribe_word_init(ref Word word);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern int transcribe_get_word(IntPtr session, int index, ref Word word);

    [DllImport("transcribe", CallingConvention = CallingConvention.Cdecl)]
    public static extern byte transcribe_was_aborted(IntPtr session);

    public static string StatusText(int status) =>
        Marshal.PtrToStringUTF8(transcribe_status_string(status)) ?? ("status " + status);

    public static byte[] Utf8Path(string path) => System.Text.Encoding.UTF8.GetBytes(path + "\0");

    /// <summary>Checks the declarations above against the loaded DLL's own struct sizes.</summary>
    public static bool ValidateAbi(out string? error)
    {
        var sizes = new (int Which, int Managed, string Name)[]
        {
            (AbiModelLoadParams, Marshal.SizeOf<ModelLoadParams>(), nameof(ModelLoadParams)),
            (AbiSessionParams, Marshal.SizeOf<SessionParams>(), nameof(SessionParams)),
            (AbiRunParams, Marshal.SizeOf<RunParams>(), nameof(RunParams)),
            (AbiWord, Marshal.SizeOf<Word>(), nameof(Word)),
            (AbiDeviceInfo, Marshal.SizeOf<DeviceInfo>(), nameof(DeviceInfo)),
            (AbiBackendInitParams, Marshal.SizeOf<BackendInitParams>(), nameof(BackendInitParams))
        };
        foreach (var (which, managed, name) in sizes)
        {
            int native = (int)transcribe_abi_struct_size(which);
            if (native != managed)
            {
                error = $"transcribe.cpp struct {name} has {native} bytes; the C# declaration has {managed}.";
                return false;
            }
        }
        error = null;
        return true;
    }
}

/// <summary>
/// Installs and loads the pinned transcribe.cpp bundle. Loading and backend registration are process-wide and
/// can only happen once; a failure is remembered and returned on later calls.
/// </summary>
internal static class TranscribeRuntime
{
    private static readonly object Sync = new();
    private static readonly SemaphoreSlim InstallGate = new(1, 1);
    private static bool _loaded;
    private static IntPtr _library;
    private static string? _loadError;
    private static string? _installedDirectory;
    private static int _preferredBackend = TranscribeNative.BackendCpu;
    private static IntPtr _preferredDevice = IntPtr.Zero;
    private static string _preferredLabel = "CPU";

    public static bool IsLoaded { get { lock (Sync) return _loaded; } }

    public static string? LastError { get { lock (Sync) return _loadError; } }

    /// <summary>"Vulkan (AMD Radeon 780M Graphics)" or "CPU": what the next session will try first.</summary>
    public static string PreferredBackendLabel { get { lock (Sync) return _preferredLabel; } }

    internal static int PreferredBackend { get { lock (Sync) return _preferredBackend; } }
    internal static IntPtr PreferredDevice { get { lock (Sync) return _preferredDevice; } }

    /// <summary>Downloads and unpacks the runtime when it is not there yet. Null when that failed.</summary>
    public static async Task<string?> EnsureInstalledAsync(Action<string>? log = null, CancellationToken ct = default)
    {
        string dir = BensonPaths.TranscribeRuntimeDirectory;
        if (HasRuntimeFiles(dir)) return dir;
        await InstallGate.WaitAsync(ct).ConfigureAwait(false);
        try
        {
            if (HasRuntimeFiles(dir)) return dir;
            Directory.CreateDirectory(dir);
            string archive = Path.Combine(Path.GetTempPath(), $"benson-transcribe-{Guid.NewGuid():N}.tar.gz");
            log?.Invoke("Cohere Transcribe: downloading the transcribe.cpp runtime (~18 MB)...");
            try
            {
                using (var http = new HttpClient { Timeout = TimeSpan.FromSeconds(120) })
                using (var resp = await http.GetAsync(TranscribeNative.ArchiveUrl, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false))
                {
                    if (resp.StatusCode != HttpStatusCode.OK)
                    {
                        lock (Sync) _loadError = $"Downloading the transcribe.cpp runtime failed: HTTP {(int)resp.StatusCode}.";
                        return null;
                    }
                    await using var input = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
                    await using var output = File.Create(archive);
                    await input.CopyToAsync(output, ct).ConfigureAwait(false);
                }

                string hash = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(archive))).ToLowerInvariant();
                if (!string.Equals(hash, TranscribeNative.ArchiveSha256, StringComparison.OrdinalIgnoreCase))
                {
                    lock (Sync) _loadError = "The transcribe.cpp runtime download did not match its pinned SHA-256.";
                    return null;
                }

                int extracted = 0;
                await using (var file = File.OpenRead(archive))
                await using (var gzip = new GZipStream(file, CompressionMode.Decompress))
                using (var reader = new TarReader(gzip))
                {
                    while (await reader.GetNextEntryAsync(copyData: false, ct).ConfigureAwait(false) is { } entry)
                    {
                        if (entry.EntryType != TarEntryType.RegularFile) continue;
                        string name = Path.GetFileName(entry.Name);
                        if (!name.EndsWith(".dll", StringComparison.OrdinalIgnoreCase)) continue;
                        string dest = Path.Combine(dir, name);
                        string tmp = dest + ".part";
                        await using (var src = entry.DataStream!)
                        await using (var dst = File.Create(tmp))
                            await src.CopyToAsync(dst, ct).ConfigureAwait(false);
                        File.Move(tmp, dest, overwrite: true);
                        extracted++;
                    }
                }
                if (extracted == 0 || !HasRuntimeFiles(dir))
                {
                    lock (Sync) _loadError = "The transcribe.cpp runtime archive held no usable DLLs.";
                    return null;
                }
                log?.Invoke($"Cohere Transcribe: transcribe.cpp {TranscribeNative.RuntimeVersion} runtime installed.");
                return dir;
            }
            catch (OperationCanceledException)
            {
                throw;
            }
            catch (Exception ex)
            {
                lock (Sync) _loadError = "Installing the transcribe.cpp runtime failed: " + ex.Message;
                return null;
            }
            finally
            {
                try { if (File.Exists(archive)) File.Delete(archive); } catch { }
            }
        }
        finally
        {
            InstallGate.Release();
        }
    }

    private static bool HasRuntimeFiles(string dir) =>
        File.Exists(Path.Combine(dir, "transcribe.dll")) &&
        File.Exists(Path.Combine(dir, "ggml.dll")) &&
        File.Exists(Path.Combine(dir, "ggml-base.dll"));

    /// <summary>Loads transcribe.dll from <paramref name="dir"/> and registers its CPU backend. Process-wide, once.</summary>
    public static bool TryLoad(string dir, out string? error)
    {
        lock (Sync)
        {
            if (_loaded)
            {
                error = null;
                return true;
            }
            if (_loadError is not null)
            {
                error = _loadError;
                return false;
            }
            try
            {
                string libPath = Path.Combine(dir, "transcribe.dll");
                if (!File.Exists(libPath))
                {
                    error = _loadError = "transcribe.dll is missing from " + dir;
                    return false;
                }
                // Its ggml modules sit next to transcribe.dll; let Windows find them there first.
                AddDllDirectory(dir);
                _library = NativeLibrary.Load(libPath, typeof(TranscribeRuntime).Assembly,
                    DllImportSearchPath.UseDllDirectoryForDependencies | DllImportSearchPath.SafeDirectories);
                NativeLibrary.SetDllImportResolver(typeof(TranscribeRuntime).Assembly, static (name, _, _) =>
                    name is "transcribe" or "transcribe.dll" ? _library : IntPtr.Zero);

                if (!TranscribeNative.ValidateAbi(out string? abiError))
                {
                    error = _loadError = abiError;
                    return false;
                }

                string? version = Marshal.PtrToStringUTF8(TranscribeNative.transcribe_version());
                if (version != TranscribeNative.RuntimeVersion)
                {
                    error = _loadError = $"transcribe.dll is version {version ?? "unknown"}; {TranscribeNative.RuntimeVersion} was expected.";
                    return false;
                }

                // Vulkan first (about 2x faster than CPU on the integrated Radeon tested), CPU always allowed as fallback.
                bool forceCpu = string.Equals(Environment.GetEnvironmentVariable("BENSON_TRANSCRIBE_CPU"), "1", StringComparison.Ordinal);
                IntPtr dirUtf8 = Marshal.StringToCoTaskMemUTF8(dir);
                int status;
                try
                {
                    var init = new TranscribeNative.BackendInitParams();
                    TranscribeNative.transcribe_backend_init_params_init(ref init);
                    init.ArtifactDirectory = dirUtf8;
                    init.AllowedBackends = forceCpu ? TranscribeNative.BackendMaskCpu : TranscribeNative.BackendMaskCpu | TranscribeNative.BackendMaskVulkan;
                    status = TranscribeNative.transcribe_init_backends_ex(ref init);
                    if (status != TranscribeNative.Ok && !forceCpu)
                    {
                        // A PC whose Vulkan module cannot load still gets the CPU backend.
                        TranscribeNative.transcribe_backend_init_params_init(ref init);
                        init.ArtifactDirectory = dirUtf8;
                        init.AllowedBackends = TranscribeNative.BackendMaskCpu;
                        status = TranscribeNative.transcribe_init_backends_ex(ref init);
                    }
                    if (status != TranscribeNative.Ok)
                    {
                        error = _loadError = "transcribe.cpp found no usable backend: " + TranscribeNative.StatusText(status);
                        return false;
                    }
                }
                finally
                {
                    Marshal.FreeCoTaskMem(dirUtf8);
                }

                _preferredBackend = TranscribeNative.BackendCpu;
                _preferredDevice = IntPtr.Zero;
                _preferredLabel = "CPU";
                if (!forceCpu) PickPreferredDevice();

                _loaded = true;
                _installedDirectory = dir;
                error = null;
                return true;
            }
            catch (Exception ex)
            {
                error = _loadError = "Loading transcribe.dll failed: " + ex.Message;
                return false;
            }
        }
    }

    /// <summary>Picks a Vulkan GPU (discrete first, then integrated) when one was registered; otherwise stays on CPU.</summary>
    private static void PickPreferredDevice()
    {
        try
        {
            int count = TranscribeNative.transcribe_device_count();
            IntPtr integrated = IntPtr.Zero;
            string integratedLabel = string.Empty;
            for (int i = 0; i < count; i++)
            {
                IntPtr handle = TranscribeNative.transcribe_device_get(i);
                if (handle == IntPtr.Zero) continue;
                var info = new TranscribeNative.DeviceInfo();
                TranscribeNative.transcribe_device_info_init(ref info);
                if (TranscribeNative.transcribe_device_get_info(handle, ref info) != TranscribeNative.Ok) continue;
                string kind = Marshal.PtrToStringUTF8(info.Kind) ?? string.Empty;
                if (!kind.Equals("vulkan", StringComparison.OrdinalIgnoreCase)) continue;
                // 0 = CPU, 1 = GPU, 2 = integrated GPU (see transcribe_device_type).
                if (info.DeviceType is not (1 or 2)) continue;
                string description = Marshal.PtrToStringUTF8(info.Description) ?? Marshal.PtrToStringUTF8(info.Name) ?? "Vulkan GPU";
                if (info.DeviceType == 1)
                {
                    _preferredBackend = TranscribeNative.BackendVulkan;
                    _preferredDevice = handle;
                    _preferredLabel = $"Vulkan ({description})";
                    return;
                }
                if (integrated == IntPtr.Zero)
                {
                    integrated = handle;
                    integratedLabel = description;
                }
            }
            if (integrated != IntPtr.Zero)
            {
                _preferredBackend = TranscribeNative.BackendVulkan;
                _preferredDevice = integrated;
                _preferredLabel = $"Vulkan ({integratedLabel})";
            }
        }
        catch
        {
            _preferredBackend = TranscribeNative.BackendCpu;
            _preferredDevice = IntPtr.Zero;
            _preferredLabel = "CPU";
        }
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern IntPtr AddDllDirectory(string newDirectory);
}

/// <summary>One transcribe.cpp model and its session. transcribe.cpp sessions are single-threaded, so callers lock.</summary>
internal sealed class TranscribeSession : IDisposable
{
    private IntPtr _model;
    private IntPtr _session;
    private TranscribeNative.AbortCallback? _abortCallback;
    private volatile bool _abortRequested;

    private TranscribeSession(IntPtr model, IntPtr session, string backend)
    {
        _model = model;
        _session = session;
        Backend = backend;
        _abortCallback = _ => _abortRequested ? (byte)1 : (byte)0;
        TranscribeNative.transcribe_set_abort_callback(_session, _abortCallback, IntPtr.Zero);
    }

    /// <summary>The backend the model actually landed on: "Vulkan0", "CPU", ...</summary>
    public string Backend { get; }

    /// <summary>Opens on Vulkan when a Vulkan GPU was found; falls back to the CPU for the same model if Vulkan cannot load it.</summary>
    public static TranscribeSession Open(string modelPath, int threads)
    {
        int backend = TranscribeRuntime.PreferredBackend;
        IntPtr device = TranscribeRuntime.PreferredDevice;
        if (TryOpen(modelPath, threads, backend, device, out TranscribeSession? session, out int status)) return session!;
        if (backend != TranscribeNative.BackendCpu &&
            TryOpen(modelPath, threads, TranscribeNative.BackendCpu, IntPtr.Zero, out session, out status))
            return session!;
        throw new InvalidOperationException("transcribe.cpp could not load the model: " + TranscribeNative.StatusText(status));
    }

    private static bool TryOpen(string modelPath, int threads, int backend, IntPtr device, out TranscribeSession? session, out int status)
    {
        session = null;
        var load = new TranscribeNative.ModelLoadParams();
        TranscribeNative.transcribe_model_load_params_init(ref load);
        load.Backend = backend;
        load.Device = device;
        status = TranscribeNative.transcribe_model_load_file(TranscribeNative.Utf8Path(modelPath), ref load, out IntPtr model);
        if (status != TranscribeNative.Ok) return false;
        try
        {
            var options = new TranscribeNative.SessionParams();
            TranscribeNative.transcribe_session_params_init(ref options);
            options.Threads = threads;
            status = TranscribeNative.transcribe_session_init(model, ref options, out IntPtr nativeSession);
            if (status != TranscribeNative.Ok)
            {
                TranscribeNative.transcribe_model_free(model);
                return false;
            }
            string actual = Marshal.PtrToStringUTF8(TranscribeNative.transcribe_model_backend(model))
                            ?? (backend == TranscribeNative.BackendVulkan ? "Vulkan" : "CPU");
            session = new TranscribeSession(model, nativeSession, actual);
            return true;
        }
        catch
        {
            TranscribeNative.transcribe_model_free(model);
            throw;
        }
    }

    /// <summary>Transcribes mono 16 kHz float PCM. Returns the full text and word timings when the model reports them.</summary>
    public (string Text, List<(string Text, double Start, double End)> Words) Run(float[] samples, CancellationToken ct)
    {
        ObjectDisposedException.ThrowIf(_session == IntPtr.Zero, this);
        _abortRequested = false;
        var parameters = new TranscribeNative.RunParams();
        TranscribeNative.transcribe_run_params_init(ref parameters);
        parameters.Timestamps = TranscribeNative.TimestampsWord;

        int status;
        using (ct.Register(() => _abortRequested = true))
        {
            try
            {
                status = RunOnce(samples, ref parameters);
            }
            finally
            {
                GC.KeepAlive(_abortCallback);
            }
        }
        if (status == TranscribeNative.ErrorUnsupportedTimestamps)
        {
            // The model may only give plain text; ask again without word timings.
            TranscribeNative.transcribe_run_params_init(ref parameters);
            parameters.Timestamps = TranscribeNative.TimestampsNone;
            status = RunOnce(samples, ref parameters);
        }
        if (ct.IsCancellationRequested) ct.ThrowIfCancellationRequested();
        if (status != TranscribeNative.Ok)
            throw new InvalidOperationException("transcribe.cpp failed: " + TranscribeNative.StatusText(status));

        string text = (Marshal.PtrToStringUTF8(TranscribeNative.transcribe_full_text(_session)) ?? string.Empty).Trim();
        var words = new List<(string, double, double)>();
        int count = TranscribeNative.transcribe_n_words(_session);
        for (int i = 0; i < count; i++)
        {
            var word = new TranscribeNative.Word();
            TranscribeNative.transcribe_word_init(ref word);
            if (TranscribeNative.transcribe_get_word(_session, i, ref word) != TranscribeNative.Ok) continue;
            string? w = Marshal.PtrToStringUTF8(word.Text);
            if (string.IsNullOrWhiteSpace(w)) continue;
            words.Add((w.Trim(), word.StartMs / 1000.0, word.EndMs / 1000.0));
        }
        return (text, words);
    }

    private unsafe int RunOnce(float[] samples, ref TranscribeNative.RunParams parameters)
    {
        fixed (float* pcm = samples)
        {
            return TranscribeNative.transcribe_run(_session, (IntPtr)pcm, samples.Length, ref parameters);
        }
    }

    public void Dispose()
    {
        if (_session != IntPtr.Zero)
        {
            TranscribeNative.transcribe_session_free(_session);
            _session = IntPtr.Zero;
        }
        if (_model != IntPtr.Zero)
        {
            TranscribeNative.transcribe_model_free(_model);
            _model = IntPtr.Zero;
        }
    }
}
