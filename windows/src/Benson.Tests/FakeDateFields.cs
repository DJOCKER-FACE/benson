using System.Globalization;
using Benson.Core.Accessibility;

namespace Benson.Tests;

/// <summary>A date field as its program behaves, for tests without the program. It has the keyboard while a box of it is chosen.</summary>
internal abstract class FakeDateField
{
    public int? At { get; protected set; }
    public bool HasKeyboard { get; set; }
    /// <summary>The program tells of what has changed only so often.</summary>
    public int TellsEveryMs { get; init; }
    /// <summary>So many keys are lost.</summary>
    public int Loses { get; set; }
    /// <summary>It never gets the keyboard.</summary>
    public bool IsDeaf { get; init; }
    public string Keys { get; private set; } = string.Empty;
    private (long At, DateReading Says)? _told;

    protected abstract DateReading Says();
    protected abstract void Digit(char key);
    protected abstract void Key(string key);
    public virtual void SetText(string text) { }

    /// <summary>What the page was told in the end.</summary>
    public abstract string Holds { get; }

    public DateReading Read(long now)
    {
        if (_told is not { } told || now - told.At >= TellsEveryMs) _told = told = (now, Says());
        return told.Says;
    }

    public virtual void Focus(int? box)
    {
        if (IsDeaf) return;
        HasKeyboard = true;
    }

    public void Type(string text)
    {
        foreach (char c in text)
        {
            Keys += c;
            if (Loses > 0) Loses--;
            else Digit(c);
        }
    }

    public void Press(string key)
    {
        Keys += $"[{key}]";
        Key(key);
    }

    protected static string Iso(int? year, int? month, int? day, int? hour, int? minute, bool hasDay, bool hasTime)
    {
        if ((hasDay && (year is null || month is null || day is null || day > DateTime.DaysInMonth(year.Value, month.Value))) || (hasTime && (hour is null || minute is null))) return string.Empty;
        return (hasDay ? $"{year:0000}-{month:00}-{day:00}" : "") + (hasDay && hasTime ? "T" : "") + (hasTime ? $"{hour:00}:{minute:00}" : "");
    }
}

/// <summary>One made of a box for each part, as browsers have them.</summary>
internal abstract class FakePageDate : FakeDateField
{
    protected sealed class Part(DatePart kind, int min, int max)
    {
        public DatePart Kind => kind;
        public int Min => min;
        public int Max => max;
        public int? Value;
        public string Buffer = string.Empty;
        public bool IsEnabled = true;
    }

    protected List<Part> Parts { get; } = [];
    protected Part? Of(DatePart kind) => Parts.Find(p => p.Kind == kind);
    protected bool HasHalf => Of(DatePart.Half) is not null;

    public override void Focus(int? box)
    {
        if (IsDeaf || box is not { } to || !Parts[to].IsEnabled) return;
        base.Focus(box);
        Go(to);
    }

    protected virtual void Go(int to)
    {
        if (At is { } from && from != to) Parts[from].Buffer = string.Empty;
        At = to;
    }

    protected void Advance()
    {
        for (int next = At!.Value + 1; next < Parts.Count; next++)
        {
            if (!Parts[next].IsEnabled) continue;
            Go(next);
            return;
        }
    }

    public override string Holds
    {
        get
        {
            int? hour = Of(DatePart.Hour)?.Value;
            if (Of(DatePart.Day) is null && Of(DatePart.Month) is { } month) return month.Value is { } m && Of(DatePart.Year)!.Value is { } y ? $"{y:0000}-{m:00}" : string.Empty;
            if (HasHalf) hour = Of(DatePart.Half)!.Value is { } half && hour is { } h ? h % 12 + 12 * half : null;
            return Iso(Of(DatePart.Year)?.Value, Of(DatePart.Month)?.Value, Of(DatePart.Day)?.Value, hour, Of(DatePart.Minute)?.Value, Of(DatePart.Day) is not null, Of(DatePart.Hour) is not null);
        }
    }

    public FakePageDate Filled(params int[] values)
    {
        for (int i = 0; i < values.Length; i++) Parts[i].Value = values[i];
        return this;
    }

    protected static string Format(Part p) => p.Value is not { } v ? string.Empty : v.ToString(p.Kind == DatePart.Year ? "0000" : "00", CultureInfo.InvariantCulture);
}

/// <summary>
/// As in Chrome and Edge (date_time_numeric_field_element.cc and date_time_symbolic_field_element.cc). Digits are kept until
/// the box is full or no other digit can follow, and a number that is too large becomes the largest. The boxes tell their
/// numbers and what they take; on Windows the field tells the whole besides.
/// </summary>
internal sealed class FakeChromiumDate : FakePageDate
{
    private readonly bool _tellsWhole;
    private readonly string[] _halves;

    /// <summary>As seen in Chrome on the Mac: an empty box says 0, and its text is "0".</summary>
    public bool SaysZero { get; init; }
    /// <summary>As seen in Chrome on the Mac: the whole stays what it was when the boxes change.</summary>
    public string? OldWhole { get; init; }
    /// <summary>The page allows only these numbers.</summary>
    public FakeChromiumDate Only(DatePart kind, int min, int max)
    {
        Parts[Parts.FindIndex(p => p.Kind == kind)] = new(kind, min, max);
        return this;
    }

    public FakeChromiumDate(IEnumerable<DatePart> parts, bool tellsWhole, params string[] halves)
    {
        (_tellsWhole, _halves) = (tellsWhole, halves is [_, _] ? halves : ["AM", "PM"]);
        bool of12 = parts.Contains(DatePart.Half);
        foreach (var kind in parts)
            Parts.Add(kind switch
            {
                DatePart.Year => new(kind, 1, 275760),
                DatePart.Month => new(kind, 1, 12),
                DatePart.Day => new(kind, 1, 31),
                DatePart.Hour => of12 ? new(kind, 1, 12) : new(kind, 0, 23),
                DatePart.Half => new(kind, 0, 1),
                _ => new(kind, 0, 59)
            });
    }

    /// <summary>The page allows only one number for this part, and that is filled in.</summary>
    public FakeChromiumDate Fixed(DatePart kind, int value)
    {
        int at = Parts.FindIndex(p => p.Kind == kind);
        Parts[at] = new(kind, value, value) { Value = value, IsEnabled = false };
        return this;
    }

    protected override DateReading Says() => new(DateWay.Boxes, OldWhole ?? (_tellsWhole ? Holds : null), [.. Parts.Select((p, i) =>
    {
        bool isHalf = p.Kind == DatePart.Half;
        int first = isHalf ? 1 : 0;
        return new DateBox(p.Value is null ? SaysZero ? "0" : string.Empty : isHalf ? _halves[p.Value.Value] : Format(p))
        {
            Number = p.Value + first ?? 0, Min = p.Min + first, Max = p.Max + first, HasKeyboard = HasKeyboard && At == i, IsEnabled = p.IsEnabled
        };
    })]);

    protected override void Digit(char key)
    {
        if (At is not { } at || Parts[at] is not { Kind: not DatePart.Half } p || !char.IsAsciiDigit(key)) return;
        int longest = p.Max.ToString(CultureInfo.InvariantCulture).Length;
        if (p.Buffer.Length >= longest) p.Buffer = p.Buffer[^(longest - 1)..];
        p.Buffer += key;
        int number = int.Parse(p.Buffer, CultureInfo.InvariantCulture);
        p.Value = number >= p.Min ? Math.Min(number, p.Max) : null;
        if (p.Buffer.Length >= longest || number * 10 > p.Max) Advance();
    }

    protected override void Key(string key)
    {
        if (At is not { } at) return;
        var p = Parts[at];
        if (key == "backspace") (p.Value, p.Buffer) = (null, string.Empty);
        if (key == "up") (p.Value, p.Buffer) = (p.Value is { } v && v < p.Max ? v + 1 : p.Min, string.Empty);
    }
}

/// <summary>
/// As in Firefox (datetimebox.js). The boxes tell only the text in them. Home and End give a box its smallest and largest
/// number but do nothing for a year, A and P choose the half of the day, and an hour can change that half.
/// </summary>
internal sealed class FakeFirefoxDate : FakePageDate
{
    private readonly string[] _halves;

    public FakeFirefoxDate(IEnumerable<DatePart> parts, params string[] halves)
    {
        _halves = halves is [_, _] ? halves : ["AM", "PM"];
        bool of12 = parts.Contains(DatePart.Half);
        foreach (var kind in parts)
            Parts.Add(kind switch
            {
                DatePart.Year => new(kind, 1, 9999),
                DatePart.Month => new(kind, 1, 12),
                DatePart.Day => new(kind, 1, 31),
                DatePart.Hour => of12 ? new(kind, 1, 12) : new(kind, 0, 23),
                DatePart.Half => new(kind, 0, 1),
                _ => new(kind, 0, 59)
            });
    }

    protected override DateReading Says() => new(DateWay.Boxes, null, [.. Parts.Select((p, i) =>
        new DateBox(p.Kind == DatePart.Half ? p.Value is { } v ? _halves[v] : string.Empty : Format(p)) { IsHalf = p.Kind == DatePart.Half, HasKeyboard = HasKeyboard && At == i })]);

    protected override void Digit(char key)
    {
        if (At is not { } at) return;
        var p = Parts[at];
        if (p.Kind == DatePart.Half)
        {
            if (key is 'a' or 'p') p.Value = key == 'a' ? 0 : 1;
            return;
        }
        if (!char.IsAsciiDigit(key)) return;
        p.Buffer += key;
        Set(p, p.Buffer);
        int number = int.Parse(p.Buffer, CultureInfo.InvariantCulture), longest = p.Kind == DatePart.Year ? 4 : 2;
        if (p.Buffer.Length < longest && number * 10 <= (p.Kind == DatePart.Hour ? 23 : p.Max)) return;
        p.Buffer = string.Empty;
        Advance();
    }

    private void Set(Part p, string text)
    {
        int number = int.Parse(text, CultureInfo.InvariantCulture);
        if (p.Kind == DatePart.Hour && Of(DatePart.Half) is { } half)
        {
            if (number == 0 && text.Length == 2) (number, half.Value) = (12, 0);
            else if (number == 12) half.Value = 1;
            else if (number < 12) half.Value ??= 0;
            else if (number < 24) (number, half.Value) = (number % 12, 1);
            else number /= 10;
        }
        if (text.Length == (p.Kind == DatePart.Year ? 4 : 2)) number = Math.Clamp(number, p.Min, p.Max);
        p.Value = number;
    }

    protected override void Key(string key)
    {
        if (At is not { } at) return;
        var p = Parts[at];
        if (key == "backspace") (p.Value, p.Buffer) = (null, string.Empty);
        if (key is "home" or "end" && p.Kind is not (DatePart.Year or DatePart.Half)) Set(p, (key == "home" ? p.Min : p.Max).ToString(CultureInfo.InvariantCulture));
    }
}

/// <summary>A field of a WPF program (DatePicker.cs). It takes a text, understands it in its own language, and shows it in that.</summary>
internal sealed class FakeTextDate(string culture, DateTime? day = null) : FakeDateField
{
    private readonly CultureInfo _culture = CultureInfo.GetCultureInfo(culture);
    private DateTime? _day = day;
    public bool IgnoresText { get; init; }

    public override string Holds => _day?.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture) ?? string.Empty;
    protected override DateReading Says() => new(DateWay.Text, _day?.ToString(_culture.DateTimeFormat.ShortDatePattern, _culture) ?? string.Empty, []) { HasKeyboard = HasKeyboard };
    protected override void Digit(char key) { }
    protected override void Key(string key) { }
    public override void SetText(string text)
    {
        if (!IgnoresText && DateTime.TryParse(text, _culture.DateTimeFormat, DateTimeStyles.None, out var day)) _day = day;
    }
}

/// <summary>
/// The picker of older Windows programs, by Microsoft's "About Date and Time Picker Controls": the arrows go from part to
/// part and round again, Home and End give a part its limits, digits come in twos, and what does not exist is refused.
/// </summary>
internal sealed class FakeOldPicker(string culture, string format, DateTime now, bool goesOn = false) : FakeDateField
{
    private readonly CultureInfo _culture = CultureInfo.GetCultureInfo(culture);
    private readonly DatePart[] _parts = [.. Order(format)];
    private DateTime _now = now;
    private string _digits = string.Empty;

    private static IEnumerable<DatePart> Order(string format)
    {
        foreach (var run in System.Text.RegularExpressions.Regex.Matches(format, @"d+|M+|y+|H+|h+|m+|s+|t+").Select(m => m.Value))
        {
            // The word for the day of the week only shows.
            if (run.StartsWith("ddd", StringComparison.Ordinal)) continue;
            yield return run[0] switch { 'd' => DatePart.Day, 'M' => DatePart.Month, 'y' => DatePart.Year, 'm' => DatePart.Minute, 's' => DatePart.Second, 't' => DatePart.Half, _ => DatePart.Hour };
        }
    }

    public override string Holds => _now.ToString("yyyy-MM-dd'T'HH:mm:ss", CultureInfo.InvariantCulture);
    protected override DateReading Says() => new(DateWay.Keys, _now.ToString(format, _culture), []) { HasKeyboard = HasKeyboard };

    /// <summary>It comes back to the part that was used last.</summary>
    public int StartsAt { get; init; }
    public override void Focus(int? box)
    {
        base.Focus(box);
        if (HasKeyboard) At ??= StartsAt;
    }

    protected override void Digit(char key)
    {
        var part = _parts[At!.Value];
        if (part == DatePart.Half) return;
        _digits += key;
        if (_digits.Length < (part == DatePart.Year ? 4 : 2)) return;
        int number = int.Parse(_digits, CultureInfo.InvariantCulture);
        _digits = string.Empty;
        // An hour of twelve stays in its half of the day.
        if (part == DatePart.Hour && format.Contains('h')) number = number is >= 1 and <= 12 ? number % 12 + (_now.Hour >= 12 ? 12 : 0) : 99;
        Set(part, number);
        if (goesOn) Move(1);
    }

    private void Set(DatePart part, int value)
    {
        int Of(DatePart p, int old) => part == p ? value : old;
        var (year, month, day) = (Of(DatePart.Year, _now.Year), Of(DatePart.Month, _now.Month), Of(DatePart.Day, _now.Day));
        if (year is < 1 or > 9999 || month is < 1 or > 12) return;
        // Another month can be shorter. A day that does not exist is refused.
        if (part is DatePart.Month or DatePart.Year) day = Math.Min(day, DateTime.DaysInMonth(year, month));
        if (day < 1 || day > DateTime.DaysInMonth(year, month) || value > 59 && part is DatePart.Minute or DatePart.Second && value > 59 || part == DatePart.Hour && value > 23) return;
        _now = new DateTime(year, month, day, Of(DatePart.Hour, _now.Hour), Of(DatePart.Minute, _now.Minute), Of(DatePart.Second, _now.Second));
    }

    private void Move(int by)
    {
        _digits = string.Empty;
        At = (At!.Value + by + _parts.Length) % _parts.Length;
    }

    protected override void Key(string key)
    {
        if (At is null) return;
        var part = _parts[At.Value];
        _digits = string.Empty;
        if (key == "right") Move(1);
        if (key == "left") Move(-1);
        if (key == "up" && part == DatePart.Half) _now = _now.AddHours(_now.Hour >= 12 ? -12 : 12);
        if (key is not ("home" or "end")) return;
        bool isEnd = key == "end";
        if (part == DatePart.Half) _now = _now.Date.AddHours(_now.Hour % 12 + (isEnd ? 12 : 0)).AddMinutes(_now.Minute).AddSeconds(_now.Second);
        else Set(part, part switch
        {
            DatePart.Year => isEnd ? 9999 : 1752,
            DatePart.Month => isEnd ? 12 : 1,
            DatePart.Day => isEnd ? DateTime.DaysInMonth(_now.Year, _now.Month) : 1,
            DatePart.Hour => isEnd ? 23 : 0,
            _ => isEnd ? 59 : 0
        });
    }
}
