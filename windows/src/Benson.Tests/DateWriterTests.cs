using System.Globalization;
using Benson.Core.Accessibility;
using Benson.Core.Brain;
using Benson.Core.Models;
using NUnit.Framework;

namespace Benson.Tests;

/// <summary>Dates that are written into fields which behave as those of the browsers and of Windows do.</summary>
[TestFixture]
public class DateWriterTests
{
    private const DatePart Y = DatePart.Year, M = DatePart.Month, D = DatePart.Day, H = DatePart.Hour, Min = DatePart.Minute, S = DatePart.Second, Half = DatePart.Half;
    private static readonly DatePart[] American = [M, D, Y], European = [D, M, Y], YearFirst = [Y, M, D];
    private static readonly DatePart[][] Orders = [American, European, YearFirst];

    private static ToolExecResult Write(FakeDateField field, string text, DatePart[]? likely = null)
    {
        var clock = new JumpClock();
        var app = new ScriptedApp(clock) { Dates = { ["arrival"] = field } };
        var node = new AXNodeSnapshot(1, DateField.Role, "Arrival", null, 100, 100, 160, 24, IsEnabled: true) { Key = "arrival" };
        return DateWriter.WriteAsync(app, new LoopTests.Hands(app), clock, node, text, CancellationToken.None, likely ?? American).GetAwaiter().GetResult();
    }

    private static void Expect(FakeDateField field, string text, string holds, string says, DatePart[]? likely = null)
    {
        var done = Write(field, text, likely);
        Assert.That(field.Holds, Is.EqualTo(holds), $"{done.Output}\n{field.Keys}");
        Assert.That(done, Is.EqualTo(new ToolExecResult(true, $"DateTimeArea \"Arrival\" now holds {says}")), field.Keys);
    }

    private static IEnumerable<TestCaseData> InEveryOrder() =>
        from order in Orders from likely in Orders from text in new[] { "2027-07-05", "2027-12-25", "2027-08-08", "2027-01-31" } select new TestCaseData(order, likely, text);

    [TestCaseSource(nameof(InEveryOrder))]
    public void AnyOrderOfAnyBrowser(DatePart[] order, DatePart[] likely, string text)
    {
        Expect(new FakeChromiumDate(order, tellsWhole: true) { TellsEveryMs = 150 }, text, text, text, likely);
        Expect(new FakeChromiumDate(order, tellsWhole: false) { TellsEveryMs = 150 }, text, text, text, likely);
        Expect(new FakeFirefoxDate(order) { TellsEveryMs = 60 }, text, text, text, likely);
        // What was in it before does not matter.
        int[] old = [.. order.Select(p => p switch { Y => 2020, M => 7, _ => 12 })];
        Expect(new FakeChromiumDate(order, tellsWhole: true).Filled(old), text, text, text, likely);
        Expect(new FakeFirefoxDate(order).Filled(old), text, text, text, likely);
    }

    [TestCase("14:30")]
    [TestCase("00:05")]
    [TestCase("12:00")]
    [TestCase("09:59")]
    [TestCase("23:00")]
    public void AnyClock(string time)
    {
        foreach (DatePart[] clock in new DatePart[][] { [H, Min], [H, Min, Half], [Half, H, Min] })
        {
            Expect(new FakeChromiumDate(clock, tellsWhole: true) { TellsEveryMs = 150 }, time, time, time);
            Expect(new FakeChromiumDate(clock, tellsWhole: false, "vorm.", "nachm."), time, time, time);
            Expect(new FakeFirefoxDate(clock, "오전", "오후") { TellsEveryMs = 60 }, time, time, time);
            foreach (var order in Orders)
            {
                string text = $"2027-07-05 {time}", holds = $"2027-07-05T{time}";
                Expect(new FakeChromiumDate([.. order, .. clock], tellsWhole: true), text, holds, text, European);
                Expect(new FakeChromiumDate([.. order, .. clock], tellsWhole: false), text, holds, text, European);
                Expect(new FakeFirefoxDate([.. order, .. clock]), text, holds, text, European);
            }
        }
    }

    [Test]
    public void SecondsAreFilledInWhereThereIsAPlaceForThem()
    {
        Expect(new FakeChromiumDate([H, Min, S], tellsWhole: false), "14:30", "14:30", "14:30");
        Expect(new FakeChromiumDate([H, Min, S, Half], tellsWhole: false), "14:30:20", "14:30", "14:30:20");
        Expect(new FakeFirefoxDate([H, Min, S]), "14:30:20", "14:30", "14:30:20");
    }

    /// <summary>A box can lose a digit that comes while it is getting the keyboard.</summary>
    [Test]
    public void ALostKeyIsNoticed()
    {
        foreach (int lost in new[] { 1, 2 })
        {
            Expect(new FakeChromiumDate(American, tellsWhole: true) { Loses = lost }, "2027-07-05", "2027-07-05", "2027-07-05");
            Expect(new FakeFirefoxDate(American) { Loses = lost }, "2027-07-05", "2027-07-05", "2027-07-05");
        }
    }

    [Test]
    public void APartThatIsFixedStaysAsItIs()
    {
        Expect(new FakeChromiumDate(American, tellsWhole: true).Fixed(Y, 2027), "2027-07-05", "2027-07-05", "2027-07-05");
        var other = new FakeChromiumDate(American, tellsWhole: true).Fixed(Y, 2028);
        var done = Write(other, "2027-07-05");
        Assert.That(done, Is.EqualTo(new ToolExecResult(false, "DateTimeArea \"Arrival\" did not take 2027-07-05: it now holds 2028-07-05.")));
    }

    [Test]
    public void ADisabledOneSaysSo()
    {
        var field = new FakeChromiumDate([Y], tellsWhole: true).Fixed(Y, 2027);
        Assert.That(Write(field, "2027-07-05"), Is.EqualTo(new ToolExecResult(false, "DateTimeArea \"Arrival\" is disabled")));
    }

    [Test]
    public void OnlyWhatWasSaidIsChanged()
    {
        var both = new FakeChromiumDate([.. American, H, Min], tellsWhole: true).Filled(7, 5, 2027, 9, 0);
        Expect(both, "14:30", "2027-07-05T14:30", "2027-07-05 14:30");
        Expect(new FakeFirefoxDate([.. American, H, Min, Half]).Filled(1, 2, 2020, 2, 30, 1), "2027-07-05", "2027-07-05T14:30", "2027-07-05");
        var empty = Write(new FakeChromiumDate([.. American, H, Min], tellsWhole: true), "2027-07-05");
        Assert.That(empty, Is.EqualTo(new ToolExecResult(false, "DateTimeArea \"Arrival\" is not complete after 2027-07-05. It may want a date and a time, such as 2027-03-04 14:30.")));
    }

    [Test]
    public void AMonth()
    {
        foreach (DatePart[] parts in new DatePart[][] { [M, Y], [Y, M] })
        {
            Expect(new FakeChromiumDate(parts, tellsWhole: true), "2027-07", "2027-07", "2027-07");
            Expect(new FakeChromiumDate(parts, tellsWhole: false), "July 2027", "2027-07", "2027-07");
            Expect(new FakeChromiumDate(parts, tellsWhole: true), "2027-07-05", "2027-07", "2027-07");
        }
        foreach (FakeDateField field in new FakeDateField[] { new FakeChromiumDate(American, tellsWhole: true).Filled(1, 2, 2020), new FakeFirefoxDate(American).Filled(1, 2, 2020), new FakeTextDate("en-US", new DateTime(2020, 1, 2)), new FakeOldPicker("en-US", "M/d/yyyy", new DateTime(2020, 1, 2)) })
        {
            Assert.That(Write(field, "July 2027").Output, Does.Contain("takes a full date or time"), "the day is missing");
            Assert.That(field.Holds, Does.StartWith("2020-01-02"));
        }
    }

    /// <summary>"00" has to be typed where an empty box says 0 already.</summary>
    [TestCase("00:00")]
    [TestCase("12:00")]
    [TestCase("14:30")]
    public void AnEmptyBoxThatSaysZeroIsStillEmpty(string time)
    {
        foreach (DatePart[] clock in new DatePart[][] { [H, Min], [H, Min, Half], [Half, H, Min] })
        {
            Expect(new FakeChromiumDate(clock, tellsWhole: true) { SaysZero = true, TellsEveryMs = 150 }, time, time, time);
            foreach (var order in Orders)
                Expect(new FakeChromiumDate([.. order, .. clock], tellsWhole: true) { SaysZero = true, OldWhole = "" }, $"2027-07-05 {time}", $"2027-07-05T{time}", $"2027-07-05 {time}", European);
        }
        Assert.That(Write(new FakeChromiumDate([H, Min], tellsWhole: true) { SaysZero = true, IsDeaf = true }, "00:00").Ok, Is.False);
        Expect(new FakeChromiumDate([M, Y], tellsWhole: true) { SaysZero = true }, "2027-07", "2027-07", "2027-07");
    }

    [Test]
    public void AWholeThatIsToldTooLateDoesNotMatter()
    {
        Expect(new FakeChromiumDate(European, tellsWhole: true) { OldWhole = "2020-01-02" }, "2027-07-05", "2027-07-05", "2027-07-05");
        Assert.That(Write(new FakeChromiumDate(European, tellsWhole: true) { OldWhole = "2027-07-05", IsDeaf = true }, "2027-07-05").Ok, Is.False, "it can also be wrong the other way round");
    }

    /// <summary>A page can allow so few days that nobody can tell the box for the day from that for the month.</summary>
    [Test]
    public void AFewDaysOnly()
    {
        foreach (var likely in Orders)
            foreach (string? old in new[] { null, "2020-01-02" })
                Expect(new FakeChromiumDate(old is null ? European : likely, tellsWhole: true) { OldWhole = old }.Only(D, 5, 9).Only(M, 5, 8), "2027-07-05", "2027-07-05", "2027-07-05", likely);
    }

    /// <summary>As in Vietnamese.</summary>
    [Test]
    public void TheTimeCanStandBeforeTheDay()
    {
        foreach (var order in Orders)
        {
            Expect(new FakeChromiumDate([H, Min, .. order], tellsWhole: true), "2027-07-05 14:30", "2027-07-05T14:30", "2027-07-05 14:30", European);
            Expect(new FakeChromiumDate([H, Min, .. order], tellsWhole: false), "2027-07-05 14:30", "2027-07-05T14:30", "2027-07-05 14:30", European);
            Expect(new FakeFirefoxDate([H, Min, .. order]), "2027-07-05 14:30", "2027-07-05T14:30", "2027-07-05 14:30", European);
        }
    }

    [TestCase("soon")]
    [TestCase("07")]
    [TestCase("2027")]
    public void WhatIsNoWholeDateIsNotTyped(string text)
    {
        var field = new FakeChromiumDate(American, tellsWhole: true);
        var done = Write(field, text);
        Assert.That(done, Is.EqualTo(new ToolExecResult(false, $"DateTimeArea \"Arrival\" takes a full date or time, such as 2027-03-04 or 14:30, so \"{text}\" was not typed.")));
        Assert.That(field.Keys, Is.Empty);
    }

    [Test]
    public void ATimeIsNotTypedIntoAFieldForADay()
    {
        foreach (FakeDateField field in new FakeDateField[] { new FakeChromiumDate(American, tellsWhole: true).Filled(1, 2, 2020), new FakeFirefoxDate(American).Filled(1, 2, 2020), new FakeFirefoxDate(YearFirst).Filled(2020, 1, 2), new FakeTextDate("en-US", new DateTime(2020, 1, 2)) })
        {
            Assert.That(Write(field, "14:30").Output, Does.Contain("takes a full date or time"));
            Assert.That(field.Holds, Is.EqualTo("2020-01-02"), "it holds what it held");
        }
        var time = new FakeFirefoxDate([H, Min, S]).Filled(9, 15, 0);
        Assert.That(Write(time, "2027-07-05").Output, Does.Contain("takes a full date or time"));
        Assert.That(time.Holds, Is.EqualTo("09:15"));
    }

    /// <summary>Success is only what the field says itself.</summary>
    [Test]
    public void AFieldThatDoesNothingIsNoSuccess()
    {
        foreach (var order in Orders)
        {
            Assert.That(Write(new FakeChromiumDate(order, tellsWhole: true) { IsDeaf = true }, "2027-07-05").Ok, Is.False);
            Assert.That(Write(new FakeFirefoxDate(order) { IsDeaf = true }, "2027-07-05").Ok, Is.False);
            var old = new FakeFirefoxDate(European) { IsDeaf = true };
            old.Filled(7, 5, 2027);
            Assert.That(Write(old, "2027-07-05").Ok, Is.False, "7 May");
        }
    }

    // ---------------- programs of Windows ----------------

    [TestCase("en-US")]
    [TestCase("en-GB")]
    [TestCase("de-DE")]
    [TestCase("sv-SE")]
    public void AFieldThatTakesAText(string culture)
    {
        foreach (var likely in Orders)
        {
            Expect(new FakeTextDate(culture), "2027-07-05", "2027-07-05", "2027-07-05", likely);
            Expect(new FakeTextDate(culture, new DateTime(2020, 1, 2)), "2027-07-05 14:30", "2027-07-05", "2027-07-05", likely);
        }
        var stubborn = Write(new FakeTextDate(culture, new DateTime(2027, 5, 7)) { IgnoresText = true }, "2027-07-05", culture == "en-US" ? American : culture == "sv-SE" ? YearFirst : European);
        Assert.That(stubborn, Is.EqualTo(new ToolExecResult(false, "DateTimeArea \"Arrival\" did not take 2027-07-05. Click its parts and type them one by one.")));
    }

    [TestCase("en-US", "M/d/yyyy")]
    [TestCase("en-US", "dddd, MMMM d, yyyy")]
    [TestCase("en-GB", "dd/MM/yyyy")]
    [TestCase("de-DE", "dddd, d. MMMM yyyy")]
    [TestCase("sv-SE", "yyyy-MM-dd")]
    public void APickerThatOnlyKnowsKeys(string culture, string format)
    {
        var before = CultureInfo.CurrentCulture;
        CultureInfo.CurrentCulture = CultureInfo.GetCultureInfo(culture);
        try
        {
            foreach (string text in new[] { "2027-07-05", "2027-03-31", "2028-02-29", "2027-12-12" })
            foreach (int start in new[] { 0, 1, 2 })
            foreach (bool goesOn in new[] { false, true })
                Expect(new FakeOldPicker(culture, format, new DateTime(2024, 2, 29), goesOn) { StartsAt = start }, text, text + "T00:00:00", text);
        }
        finally { CultureInfo.CurrentCulture = before; }
    }

    [TestCase("HH:mm:ss", "14:30", "2024-02-29T14:30:00", "14:30")]
    [TestCase("h:mm:ss tt", "14:30", "2024-02-29T14:30:00", "14:30")]
    [TestCase("h:mm tt", "00:05", "2024-02-29T00:05:07", "00:05")]
    [TestCase("M/d/yyyy h:mm tt", "2027-07-05 14:30", "2027-07-05T14:30:07", "2027-07-05 14:30")]
    [TestCase("M/d/yyyy h:mm tt", "2027-07-05", "2027-07-05T16:08:07", "2027-07-05 16:08")]
    [TestCase("dd/MM/yyyy HH:mm", "09:15", "2024-02-29T09:15:07", "2024-02-29 09:15")]
    [SetCulture("en-US")]
    public void APickerWithATime(string format, string text, string holds, string says)
    {
        foreach (bool goesOn in new[] { false, true })
            Expect(new FakeOldPicker("en-US", format, new DateTime(2024, 2, 29, 16, 8, 7), goesOn) { StartsAt = 1 }, text, holds, says);
    }

    [Test]
    public void APickerThatDoesNotListenSaysSo()
    {
        var done = Write(new FakeOldPicker("en-US", "M/d/yyyy", new DateTime(2024, 2, 29)) { IsDeaf = true }, "2027-07-05");
        Assert.That(done, Is.EqualTo(new ToolExecResult(false, "DateTimeArea \"Arrival\" did not take 2027-07-05. Click its parts and type them one by one.")));
    }
}
