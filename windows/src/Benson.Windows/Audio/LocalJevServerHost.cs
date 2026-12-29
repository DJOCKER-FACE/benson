using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Text;
using Benson.Core.Models;

namespace Benson.Windows.Audio;

/// <summary>
/// Runs Benson's local OneJev (System One) helper server as a managed sidecar, so the user never starts a server by hand.
/// - Started on demand, the first time a helper check is sent to a loopback endpoint (default 127.0.0.1:8000).
/// - The server exits by itself after <see cref="IdleExitSeconds"/> without a request (frees ~1.2 GB of RAM); the next
///   helper request starts it again.
/// - Quitting Benson stops the server it started. An already-running server (e.g. Flide) is used but never stopped.
/// - Scripts ship in Resources\OneJev; the Python environment and the model are created once under
///   %LOCALAPPDATA%\Benson\Runtime\onejev\venv and %LOCALAPPDATA%\Benson\Models\OneJev.
/// </summary>
public sealed class LocalJevServerHost : IDisposable
{
    /// <summary>After this long without a helper request the server unloads the model (frees ~1.6 GB) and reloads it on demand.</summary>
    public const int IdleUnloadSeconds = 60;
    /// <summary>After this long idle the sidecar process exits by itself (frees the PyTorch runtime too); Benson starts it again when needed.</summary>
    public const int IdleExitSeconds = 300;
    /// <summary>How long a helper request waits for a server that is still starting; after that the request fails fast and Benson falls back for that check.</summary>
    private const int RequestWaitMs = 2500;
    private const string ServerFileName = "server.py";

    private static readonly HttpClient HealthClient = new(new SocketsHttpHandler
    {
        UseProxy = false,
        ConnectTimeout = TimeSpan.FromMilliseconds(350)
    })
    {
        Timeout = TimeSpan.FromMilliseconds(900)
    };

    private readonly Action<string> _log;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly object _processLock = new();
    private Process? _process;
    private int _startedPort;
    private DateTime _lastHealthCheckUtc = DateTime.MinValue;
    private bool _externalHealthy;
    private bool _ownedReady;
    private bool _disposed;

    public LocalJevServerHost(Action<string>? log = null)
    {
        _log = log ?? (_ => { });
    }

    /// <summary>The bridge scripts bundled with the app (server.py, onejev_prompt.py, download_model.py, requirements.txt).</summary>
    public static string ResourcesDirectory => Path.Combine(AppContext.BaseDirectory, "Resources", "OneJev");

    /// <summary>The shared official OmniJev/OneJev1.6-0.8B model folder (also used by tools/onejev-local/start.ps1).</summary>
    public static string ModelDirectory => Path.Combine(BensonPaths.DataDirectory, "Models", "OneJev", "OneJev1.6-0.8B");

    /// <summary>The shared Python environment for the bridge (also used by tools/onejev-local/start.ps1).</summary>
    public static string VenvDirectory => Path.Combine(BensonPaths.DataDirectory, "Runtime", "onejev", "venv");

    /// <summary>True when this sidecar owns a running server process right now.</summary>
    public bool HasRunningServer
    {
        get
        {
            lock (_processLock) return _process is { HasExited: false };
        }
    }

    /// <summary>
    /// Makes sure a System One server answers at <paramref name="endpoint"/>. For a loopback HTTP URL that is Benson's
    /// own sidecar, started here when it is not already running. Any other URL is left alone.
    /// </summary>
    public async Task EnsureRunningAsync(Uri endpoint, CancellationToken ct = default)
    {
        if (_disposed) return;
        if (!TryGetLocalPort(endpoint, out int port)) return;

        lock (_processLock)
        {
            if (_process is { HasExited: false } && _startedPort == port && _ownedReady) return;
        }
        if (_externalHealthy && DateTime.UtcNow - _lastHealthCheckUtc < TimeSpan.FromSeconds(2)) return;

        if (await IsHealthyAsync(port, ct).ConfigureAwait(false))
        {
            lock (_processLock)
            {
                if (_process is { HasExited: false } && _startedPort == port) _ownedReady = true;
            }
            _externalHealthy = true;
            _lastHealthCheckUtc = DateTime.UtcNow;
            return;
        }
        _externalHealthy = false;

        try
        {
            await _gate.WaitAsync(ct).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            return;
        }
        try
        {
            if (_disposed) return;
            bool alive;
            lock (_processLock)
            {
                alive = _process is { HasExited: false } && _startedPort == port;
            }
            if (alive)
            {
                // Still starting (first load of the official model takes a few seconds). Wait a little, never long.
                if (await WaitHealthyAsync(port, RequestWaitMs, ct).ConfigureAwait(false))
                {
                    lock (_processLock) _ownedReady = true;
                }
                return;
            }
            if (await IsHealthyAsync(port, ct).ConfigureAwait(false))
            {
                _externalHealthy = true;
                _lastHealthCheckUtc = DateTime.UtcNow;
                return;
            }
            StopOwned();
            await StartOwnedAsync(port, ct).ConfigureAwait(false);
        }
        finally
        {
            _gate.Release();
        }
    }

    /// <summary>
    /// Called when a session wakes or the app starts: makes sure the sidecar exists and asks it to load the model
    /// now, in the background, so the first helper check does not wait for it.
    /// </summary>
    public async Task WarmupAsync(Uri endpoint, CancellationToken ct = default)
    {
        if (_disposed || !TryGetLocalPort(endpoint, out int port)) return;
        try
        {
            await EnsureRunningAsync(endpoint, ct).ConfigureAwait(false);
            if (await IsHealthyAsync(port, ct).ConfigureAwait(false))
            {
                using var timeout = CancellationTokenSource.CreateLinkedTokenSource(ct);
                timeout.CancelAfter(TimeSpan.FromSeconds(40));
                using var resp = await HealthClient.GetAsync($"http://127.0.0.1:{port}/warmup", timeout.Token).ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException)
        {
        }
        catch
        {
        }
    }

    private static async Task<bool> WaitHealthyAsync(int port, int waitMs, CancellationToken ct)
    {
        var sw = Stopwatch.StartNew();
        while (sw.ElapsedMilliseconds < waitMs)
        {
            if (await IsHealthyAsync(port, ct).ConfigureAwait(false)) return true;
            try { await Task.Delay(120, ct).ConfigureAwait(false); }
            catch (OperationCanceledException) { return false; }
        }
        return await IsHealthyAsync(port, ct).ConfigureAwait(false);
    }

    private static bool TryGetLocalPort(Uri endpoint, out int port)
    {
        port = 0;
        if (endpoint is null || !endpoint.IsAbsoluteUri) return false;
        if (!endpoint.Scheme.Equals("http", StringComparison.OrdinalIgnoreCase)) return false;
        string host = endpoint.Host.Trim('[', ']').ToLowerInvariant();
        if (host is not ("127.0.0.1" or "localhost" or "::1")) return false;
        port = endpoint.Port;
        return port is > 0 and <= 65535;
    }

    private static async Task<bool> IsHealthyAsync(int port, CancellationToken ct)
    {
        try
        {
            using var timeout = CancellationTokenSource.CreateLinkedTokenSource(ct);
            timeout.CancelAfter(TimeSpan.FromMilliseconds(850));
            using var resp = await HealthClient.GetAsync($"http://127.0.0.1:{port}/health", timeout.Token).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode) return false;
            string body = await resp.Content.ReadAsStringAsync(timeout.Token).ConfigureAwait(false);
            return body.Contains("\"status\"", StringComparison.Ordinal) && body.Contains("ok", StringComparison.Ordinal);
        }
        catch
        {
            return false;
        }
    }

    private async Task StartOwnedAsync(int port, CancellationToken ct)
    {
        string? python = await EnsureEnvironmentAsync(ct).ConfigureAwait(false);
        if (python is null) return;

        string resources = ResourcesDirectory;
        int threads = Math.Clamp(Environment.ProcessorCount * 3 / 4, 2, 12);
        var psi = new ProcessStartInfo(python)
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            WorkingDirectory = resources
        };
        psi.ArgumentList.Add(Path.Combine(resources, ServerFileName));
        psi.ArgumentList.Add("--host");
        psi.ArgumentList.Add("127.0.0.1");
        psi.ArgumentList.Add("--port");
        psi.ArgumentList.Add(port.ToString(System.Globalization.CultureInfo.InvariantCulture));
        psi.ArgumentList.Add("--model-dir");
        psi.ArgumentList.Add(ModelDirectory);
        psi.ArgumentList.Add("--threads");
        psi.ArgumentList.Add(threads.ToString(System.Globalization.CultureInfo.InvariantCulture));
        psi.ArgumentList.Add("--idle-unload");
        psi.ArgumentList.Add(IdleUnloadSeconds.ToString(System.Globalization.CultureInfo.InvariantCulture));
        psi.ArgumentList.Add("--idle-exit");
        psi.ArgumentList.Add(IdleExitSeconds.ToString(System.Globalization.CultureInfo.InvariantCulture));
        psi.Environment["PYTHONUNBUFFERED"] = "1";
        psi.Environment["PYTHONIOENCODING"] = "utf-8";

        var tail = new StringBuilder();
        void Collect(string? line)
        {
            if (string.IsNullOrWhiteSpace(line)) return;
            string clean = line.Trim().TrimEnd('\r');
            if (clean.Length == 0) return;
            lock (tail)
            {
                tail.AppendLine(clean);
                if (tail.Length > 3000) tail.Remove(0, tail.Length - 3000);
            }
            // Put the server's own lifecycle lines (model loaded/unloaded, listening) in the app log so it is visible
            // when the local helper is up, when its model went to sleep and when it woke again. Progress bars stay out.
            if (!clean.StartsWith("Loading weights:", StringComparison.Ordinal) &&
                (clean.Contains("Loaded ", StringComparison.Ordinal) ||
                 clean.Contains("unloaded", StringComparison.OrdinalIgnoreCase) ||
                 clean.Contains("listening on", StringComparison.OrdinalIgnoreCase) ||
                 clean.Contains("Traceback", StringComparison.Ordinal) ||
                 clean.Contains("Error", StringComparison.OrdinalIgnoreCase) ||
                 clean.Contains("Exception", StringComparison.OrdinalIgnoreCase) ||
                 clean.Contains("not found", StringComparison.OrdinalIgnoreCase)))
            {
                _log($"OneJev local: {clean}");
            }
        }

        var proc = new Process { StartInfo = psi };
        proc.OutputDataReceived += (_, e) => Collect(e.Data);
        proc.ErrorDataReceived += (_, e) => Collect(e.Data);
        try
        {
            if (!proc.Start())
            {
                _log("OneJev local: could not start the local helper server.");
                proc.Dispose();
                return;
            }
        }
        catch (Exception ex)
        {
            _log("OneJev local: could not start the local helper server: " + ex.Message);
            proc.Dispose();
            return;
        }
        proc.BeginOutputReadLine();
        proc.BeginErrorReadLine();
        lock (_processLock)
        {
            _process = proc;
            _startedPort = port;
            _ownedReady = false;
        }

        var waited = Stopwatch.StartNew();
        while (waited.ElapsedMilliseconds < RequestWaitMs)
        {
            ct.ThrowIfCancellationRequested();
            if (proc.HasExited)
            {
                string detail;
                lock (tail) detail = tail.ToString().Trim();
                _log($"OneJev local: the helper server stopped while starting (exit {proc.ExitCode}){(detail.Length > 0 ? ": " + detail.Replace('\n', ' ') : ".")}");
                lock (_processLock)
                {
                    if (ReferenceEquals(_process, proc)) { _process = null; _ownedReady = false; }
                }
                proc.Dispose();
                return;
            }
            if (await IsHealthyAsync(port, ct).ConfigureAwait(false))
            {
                lock (_processLock)
                {
                    if (ReferenceEquals(_process, proc)) _ownedReady = true;
                }
                _log($"OneJev local: helper server ready on 127.0.0.1:{port} ({threads} threads; unloads its model after {IdleUnloadSeconds}s idle).");
                return;
            }
            await Task.Delay(120, ct).ConfigureAwait(false);
        }
        // The official model takes several seconds to import and load on the CPU. Let it finish in the background:
        // this helper request (if any) falls back for this one check, and the next one finds the server ready.
        if (!proc.HasExited)
        {
            _log($"OneJev local: helper server still starting on 127.0.0.1:{port} (it will be ready in a few seconds).");
            _ = Task.Run(async () =>
            {
                for (int i = 0; i < 400 && !_disposed; i++)
                {
                    try { await Task.Delay(300).ConfigureAwait(false); } catch { return; }
                    if (proc.HasExited) return;
                    if (await IsHealthyAsync(port, CancellationToken.None).ConfigureAwait(false))
                    {
                        bool ours;
                        lock (_processLock)
                        {
                            ours = ReferenceEquals(_process, proc);
                            if (ours) _ownedReady = true;
                        }
                        if (ours) _log($"OneJev local: helper server ready on 127.0.0.1:{port} ({threads} threads; unloads its model after {IdleUnloadSeconds}s idle).");
                        return;
                    }
                }
            });
        }
    }

    private async Task<string?> EnsureEnvironmentAsync(CancellationToken ct)
    {
        string resources = ResourcesDirectory;
        string script = Path.Combine(resources, ServerFileName);
        if (!File.Exists(script))
        {
            _log("OneJev local: bridge scripts were not found at " + resources);
            return null;
        }

        string python = Path.Combine(VenvDirectory, "Scripts", "python.exe");
        if (!File.Exists(python))
        {
            if (!await CreateVenvAsync(resources, python, ct).ConfigureAwait(false)) return null;
        }

        string weights = Path.Combine(ModelDirectory, "model.safetensors");
        string config = Path.Combine(ModelDirectory, "config.json");
        if (!File.Exists(weights) || !File.Exists(config))
        {
            _log("OneJev local: downloading the official OmniJev/OneJev1.6-0.8B model (~1.7 GB, first run only)\u2026");
            Directory.CreateDirectory(ModelDirectory);
            var (code, output) = await RunToolAsync(python, [Path.Combine(resources, "download_model.py"), "--model-dir", ModelDirectory], ct).ConfigureAwait(false);
            if (code != 0 || !File.Exists(weights) || !File.Exists(config))
            {
                _log("OneJev local: model download failed" + Tail(output));
                return null;
            }
            _log("OneJev local: model downloaded to " + ModelDirectory);
        }
        return python;
    }

    private async Task<bool> CreateVenvAsync(string resources, string python, CancellationToken ct)
    {
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(VenvDirectory)!);
            string requirements = Path.Combine(resources, "requirements.txt");
            string? uv = FindOnPath("uv.exe") ?? FindFirstExisting(
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".local", "bin", "uv.exe"),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".cargo", "bin", "uv.exe"),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Programs", "uv", "uv.exe"),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Microsoft", "WinGet", "Links", "uv.exe"));
            if (uv is not null)
            {
                _log("OneJev local: creating the Python environment (first run only)\u2026");
                var venv = await RunToolAsync(uv, ["venv", VenvDirectory, "--python", "3.12"], ct).ConfigureAwait(false);
                if (venv.Code != 0)
                    venv = await RunToolAsync(uv, ["venv", VenvDirectory], ct).ConfigureAwait(false);
                if (venv.Code != 0 || !File.Exists(python))
                {
                    _log("OneJev local: could not create the Python environment" + Tail(venv.Output));
                    return false;
                }
                var install = await RunToolAsync(uv, ["pip", "install", "--python", python, "-r", requirements], ct).ConfigureAwait(false);
                if (install.Code != 0 || !File.Exists(python))
                {
                    _log("OneJev local: installing the Python packages failed" + Tail(install.Output));
                    return false;
                }
                return true;
            }

            string? systemPython = FindOnPath("python.exe");
            if (systemPython is null)
            {
                _log("OneJev local: install uv (https://docs.astral.sh/uv/) or Python 3.10+ once to run the local OneJev helper.");
                return false;
            }
            _log("OneJev local: creating the Python environment (first run only)\u2026");
            var made = await RunToolAsync(systemPython, ["-m", "venv", VenvDirectory], ct).ConfigureAwait(false);
            if (made.Code != 0 || !File.Exists(python))
            {
                _log("OneJev local: could not create the Python environment" + Tail(made.Output));
                return false;
            }
            var pip = await RunToolAsync(python, ["-m", "pip", "install", "-r", requirements], ct).ConfigureAwait(false);
            if (pip.Code != 0)
            {
                _log("OneJev local: installing the Python packages failed" + Tail(pip.Output));
                return false;
            }
            return true;
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex)
        {
            _log("OneJev local: setting up the Python environment failed: " + ex.Message);
            return false;
        }
    }

    private static async Task<(int Code, string Output)> RunToolAsync(string fileName, IReadOnlyList<string> args, CancellationToken ct)
    {
        var psi = new ProcessStartInfo(fileName)
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true
        };
        foreach (string arg in args) psi.ArgumentList.Add(arg);
        psi.Environment["PYTHONUNBUFFERED"] = "1";
        psi.Environment["PYTHONIOENCODING"] = "utf-8";
        try
        {
            using var proc = Process.Start(psi);
            if (proc is null) return (-1, "could not start " + Path.GetFileName(fileName));
            Task<string> outTask = proc.StandardOutput.ReadToEndAsync(ct);
            Task<string> errTask = proc.StandardError.ReadToEndAsync(ct);
            await proc.WaitForExitAsync(ct).ConfigureAwait(false);
            string output = (await outTask.ConfigureAwait(false)) + (await errTask.ConfigureAwait(false));
            return (proc.ExitCode, output);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex)
        {
            return (-1, ex.Message);
        }
    }

    private static string Tail(string output)
    {
        string clean = (output ?? string.Empty).Replace('\r', ' ').Trim();
        if (clean.Length == 0) return ".";
        return ": " + (clean.Length <= 400 ? clean : clean[^400..]);
    }

    private static string? FindOnPath(string fileName)
    {
        string? path = Environment.GetEnvironmentVariable("PATH");
        if (string.IsNullOrEmpty(path)) return null;
        foreach (string dir in path.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
        {
            try
            {
                string candidate = Path.Combine(dir.Trim().Trim('"'), fileName);
                if (File.Exists(candidate)) return candidate;
            }
            catch { }
        }
        return null;
    }

    private static string? FindFirstExisting(params string[] paths)
    {
        foreach (string p in paths)
        {
            try { if (File.Exists(p)) return p; } catch { }
        }
        return null;
    }

    /// <summary>Stops the server only if Benson started it; an external server (e.g. Flide) is left alone.</summary>
    public void StopOwnedServer() => StopOwned();

    private void StopOwned()
    {
        Process? proc;
        lock (_processLock)
        {
            proc = _process;
            _process = null;
            _startedPort = 0;
            _ownedReady = false;
        }
        if (proc is null) return;
        try
        {
            if (!proc.HasExited)
            {
                proc.Kill(entireProcessTree: true);
                proc.WaitForExit(2000);
            }
        }
        catch { }
        try { proc.Dispose(); } catch { }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        StopOwned();
    }
}
