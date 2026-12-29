namespace Benson.Core.Networking;

/// <summary>
/// The official DeepSeek platform (platform.deepseek.com): its OpenAI-compatible endpoint (<c>/chat/completions</c>),
/// its model names and the small request differences that keep tool calling reliable there.
/// </summary>
public static class DeepSeekCatalog
{
    public const string BaseUrl = "https://api.deepseek.com";
    public const string ModelsUrl = "https://api.deepseek.com/models";
    public const string BillingUrl = "https://platform.deepseek.com/top_up";
    public const string KeysUrl = "https://platform.deepseek.com/api_keys";

    /// <summary>The default: DeepSeek V4.1 Flash, which reads screenshots and calls tools ($0.15 / $1M input off-peak).</summary>
    public const string DefaultModel = "deepseek-flash";

    /// <summary>The stronger text-only model: its requests do not take screenshots.</summary>
    public const string ProModel = "deepseek-v4-pro";

    public sealed record ModelOption(string Id, string Label, bool Vision);

    /// <summary>What the model picker offers, in order.</summary>
    public static IReadOnlyList<ModelOption> Models { get; } =
    [
        new(DefaultModel, "deepseek-flash (V4.1 Flash, vision)", Vision: true),
        new(ProModel, "deepseek-v4-pro (no vision)", Vision: false)
    ];

    public static string DisplayName(string? modelId)
    {
        string id = (modelId ?? string.Empty).Trim();
        return id.Length == 0 ? DefaultModel : id;
    }

    /// <summary>True when <paramref name="modelId"/> is the text-only Pro model, which cannot read screenshots.</summary>
    public static bool IsTextOnly(string? modelId) =>
        string.Equals((modelId ?? string.Empty).Trim(), ProModel, StringComparison.OrdinalIgnoreCase);

    /// <summary>True when <paramref name="uri"/> points at the official DeepSeek API (or one of its subdomains).</summary>
    public static bool IsDeepSeekEndpoint(Uri? uri)
    {
        if (uri is null || !uri.IsAbsoluteUri) return false;
        string host = uri.Host.Trim('[', ']').ToLowerInvariant();
        return host == "api.deepseek.com" || host.EndsWith(".api.deepseek.com", StringComparison.Ordinal) || host == "deepseek.com";
    }
}
