using System.Globalization;
using System.Text.RegularExpressions;

namespace Benson.Core.Accessibility;

/// <summary>
/// The date picker of older Windows apps. It tells only the one text that it shows, such as "Monday, 5 July 2027", and
/// in which of its parts the keys go it does not say. Windows describes four keys that do: the left and right arrows go
/// from part to part, Home gives a part its lowest value and End its highest.
/// </summary>
internal static partial class DatePicker
{
    /// <summary>The numbers and words of the text, from left to right.</summary>
    public static IReadOnlyList<string> Pieces(string text) => [.. Piece().Matches(text).Select(m => m.Value)];

    [GeneratedRegex(@"\p{L}[\p{L}\p{M}.]*|\p{Nd}+")]
    private static partial Regex Piece();

    public static bool IsNumber(string piece) => DateBox.Digits(piece) is not null;

    /// <summary>
    /// Which piece the keys go to, and what it is for, by what Home and End made of the text. Null when that is not certain,
    /// or not yet: a minute is known by the hour before it.
    /// </summary>
    public static (int Piece, DatePart Part, bool HasHalf)? Between(string low, string high, IReadOnlyDictionary<int, DatePart> known)
    {
        var (a, b) = (Pieces(low), Pieces(high));
        if (a.Count != b.Count) return null;
        var changed = Enumerable.Range(0, a.Count).Where(i => a[i] != b[i]).ToList();
        // The word for the day of the week changes with the date, and the 29th of February with the year.
        var numbers = changed.Where(i => IsNumber(a[i]) && IsNumber(b[i])).OrderByDescending(i => Math.Abs(DateBox.Digits(b[i])!.Value - DateBox.Digits(a[i])!.Value)).ToList();
        if (changed.FindIndex(i => MonthOf(a[i]) == 1 && MonthOf(b[i]) == 12) is >= 0 and var named && numbers.Count == 0) return (changed[named], DatePart.Month, false);
        if (numbers.Count == 0) return changed is [var word] && known.Values.Contains(DatePart.Hour) ? (word, DatePart.Half, false) : null;
        int at = numbers[0];
        int? hour = known.Where(k => k.Value == DatePart.Hour).Select(k => (int?)k.Key).FirstOrDefault();
        return (DateBox.Digits(a[at]), DateBox.Digits(b[at])) switch
        {
            (12, 11) => (at, DatePart.Hour, true),
            (0, 23) => (at, DatePart.Hour, false),
            (0, 59) when at == hour + 1 => (at, DatePart.Minute, false),
            (0, 59) when at == hour + 2 => (at, DatePart.Second, false),
            (1, 12) => (at, DatePart.Month, false),
            (1, >= 28 and <= 31) => (at, DatePart.Day, false),
            (_, > 999) => (at, DatePart.Year, false),
            _ => null
        };
    }

    private static int? MonthOf(string piece) => IsNumber(piece) ? null : WrittenDate.MonthIn(piece);

    /// <summary>The number that a piece stands for. Null for a word that says nothing.</summary>
    public static int? NumberOf(string piece, DatePart part)
    {
        if (part == DatePart.Month && !IsNumber(piece)) return MonthOf(piece);
        if (part != DatePart.Half) return DateBox.Digits(piece);
        var says = CultureInfo.CurrentCulture.DateTimeFormat;
        bool Is(string word) => word.Length > 0 && string.Equals(word.Replace(" ", string.Empty), piece, StringComparison.CurrentCultureIgnoreCase);
        return Is(says.PMDesignator) ? 1 : Is(says.AMDesignator) ? 0 : null;
    }
}
