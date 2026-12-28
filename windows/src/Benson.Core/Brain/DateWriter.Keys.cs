using Benson.Core.Accessibility;
using Benson.Core.Models;

namespace Benson.Core.Brain;

internal sealed partial class DateWriter
{
    private const int KeyMs = 200, MostSteps = 16;

    private string Whole() => _app.ReadDate(_field)?.Whole ?? string.Empty;

    /// <summary>See <see cref="DatePicker"/>. What a part held is written back when nobody asked for another number in it.</summary>
    private async Task<ToolExecResult> ByKeysAsync(CancellationToken ct)
    {
        var old = DatePicker.Pieces(Whole());
        // A day cannot be left out where there is a place for it.
        bool isMonth = _wanted.Day is { Day: null };
        if (isMonth && WrittenDate.Read(Whole(), _likely)?.Day?.Day is not null) return NotADate();
        var parts = new SortedDictionary<int, DatePart>();
        bool hasHalf = false;
        int? Target(int piece) => DateField.Number(parts[piece], _wanted, hasHalf) ?? (piece < old.Count ? DatePicker.NumberOf(old[piece], parts[piece]) : null);
        bool Is(int piece, int? number) => DatePicker.Pieces(Whole()) is var now && piece < now.Count && DatePicker.NumberOf(now[piece], parts[piece]) == number;

        _app.FocusDate(_field, null);
        bool hasKeyboard = await WaitsAsync(DateField.KeyboardMs, () => _app.ReadDate(_field)?.HasKeyboard == true, ct).ConfigureAwait(false);
        for (int i = 0, last = -1; hasKeyboard && i < (parts.Count == 0 ? MostSteps / 2 : MostSteps) && !IsDone(); i++)
        {
            if (_app.IsSecureInputEnabled()) return new(false, SecureInput);
            string low = await AfterAsync("home", ct).ConfigureAwait(false), high = await AfterAsync("end", ct).ConfigureAwait(false);
            bool isAgain = false;
            if (DatePicker.Between(low, high, parts) is { } here)
            {
                isAgain = parts.ContainsKey(here.Piece) && last != here.Piece;
                last = here.Piece;
                parts[here.Piece] = here.Part;
                hasHalf |= here.HasHalf;
                if (Target(here.Piece) is { } number) await PutAsync(here.Piece, here.Part, number).ConfigureAwait(false);
                if (isMonth && here.Part == DatePart.Day) return NotADate();
            }
            // Should typing go on to the next part by itself, every second one would be left out. The second time round it is not helped on.
            if (!isAgain && !IsDone()) _input.PressKey("right");
        }
        var pieces = DatePicker.Pieces(Whole());
        var holds = parts.Count > 0 && pieces.Count > parts.Keys.Max() ? DateField.Held([.. parts.Select(p => DatePicker.NumberOf(pieces[p.Key], p.Value))], [.. parts.Values]) : null;
        if (holds is null || (_wanted.Day is not null && holds.Day is null && old.Count(DatePicker.IsNumber) > parts.Count)) return new(false, DateField.NativeDetail(_what, _wanted, ok: false));
        var (ok, detail) = DateField.Detail(_what, _wanted, holds);
        return new(ok, detail);

        // Every number and month in it is known, and is what it should be.
        bool IsDone() => parts.Count > 0 && (!hasHalf || parts.ContainsValue(DatePart.Half)) && Enumerable.Range(0, old.Count).All(p => parts.ContainsKey(p) ? Is(p, Target(p)) : DatePicker.NumberOf(old[p], DatePart.Month) is null);

        // A day that the month does not have yet is refused, and is typed again the next time round.
        async Task PutAsync(int piece, DatePart part, int number)
        {
            if (Is(piece, number)) return;
            if (part == DatePart.Half) _input.PressKey("up");
            else foreach (char digit in DateField.Digits(number, part)) await _input.TypeByKeysAsync(digit.ToString(), ct).ConfigureAwait(false);
            await WaitsAsync(KeyMs, () => Is(piece, number), ct).ConfigureAwait(false);
        }
    }

    private async Task<string> AfterAsync(string key, CancellationToken ct)
    {
        string before = Whole();
        _input.PressKey(key);
        await WaitsAsync(KeyMs, () => Whole() != before, ct).ConfigureAwait(false);
        return Whole();
    }
}
