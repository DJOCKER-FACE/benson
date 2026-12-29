using Benson.Core.Models;
using Benson.Core.Networking;
using Benson.Core.Security;

namespace Benson.Core.State;

/// <summary>The helper model: which one is in use, and the words Settings has for it on Windows and Linux.</summary>
public static class HelperModels
{
    public const string Title = "Helper model";

    private static string WhatItDoes =>
        $"A small, fast model that tells when you're talking to {AssistantName.Current} and not about it, picks the right button and spots " +
        $"web pages that try to trick {AssistantName.Current}. Each check costs far less than a cent.";

    public static readonly HelperModelChoice[] All = [HelperModelChoice.Google, HelperModelChoice.Jev, HelperModelChoice.Local];

    /// <summary>
    /// The one the user picked. Before that, the one with a saved key, and Google's when both or neither have one.
    /// The local OneJev helper is never picked by itself: it only runs when the user chose it and started its server.
    /// </summary>
    public static HelperModelChoice InUse(HelperModelChoice? picked, bool hasGoogleKey, bool hasJevKey) =>
        picked ?? (hasJevKey && !hasGoogleKey ? HelperModelChoice.Jev : HelperModelChoice.Google);

    public static SecretAccount Account(this HelperModelChoice helper) => helper switch
    {
        HelperModelChoice.Jev => SecretAccount.Jev,
        HelperModelChoice.Local => SecretAccount.JevLocal,
        _ => SecretAccount.GeminiDecision
    };

    public static string DisplayName(this HelperModelChoice helper) => helper switch
    {
        HelperModelChoice.Jev => "Jev",
        HelperModelChoice.Local => "OneJev (local)",
        _ => "Google Decision 2"
    };

    public static string KeyName(this HelperModelChoice helper) => helper switch
    {
        HelperModelChoice.Jev => "TypeSafe Jev key",
        HelperModelChoice.Local => "Local server key (optional)",
        _ => "Google AI Studio key"
    };

    public static string Detail(LLMProviderChoice provider) => provider switch
    {
        LLMProviderChoice.OpenRouter =>
            $"Optional. Your OpenRouter key already checks whether you're talking to {AssistantName.Current}. A key here also helps it pick " +
            "the right button and spot web pages that try to trick it.",
        LLMProviderChoice.Custom or LLMProviderChoice.DeepSeek => "Optional. " + WhatItDoes + " The local OneJev option runs on this computer for free.",
        _ => WhatItDoes
    };

    public static string Note(this HelperModelChoice helper) => helper switch
    {
        HelperModelChoice.Jev =>
            $"{AssistantName.Current} sends what it checks to TypeSafe, who make Jev. Jev also finds icons that have no label.",
        HelperModelChoice.Local =>
            $"Runs on this computer: {AssistantName.Current} sends nothing to a helper cloud. Start the local OneJev server first " +
            $"(default {JevAccess.DefaultLocalEndpoint}). The text-only bridge answers yes/no, choice and name checks; " +
            "image grounding needs the full OneJev model served by Flide.",
        _ =>
            $"{AssistantName.Current} sends what it checks to Google. On Google's free plan, Google may use it to improve its products, and " +
            "people may read or hear it. With billing on, Google doesn't use it that way."
    };
}
