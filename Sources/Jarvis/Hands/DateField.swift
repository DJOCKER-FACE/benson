import AppKit
import ApplicationServices
import Foundation

/// A day, a time, or both, as somebody writes it.
struct WrittenDate: Equatable {
    struct Day: Equatable { var year: Int, month: Int, day: Int }
    struct Time: Equatable { var hour: Int, minute: Int, second = 0 }
    var day: Day?
    var time: Time?

    init(day: Day? = nil, time: Time? = nil) { (self.day, self.time) = (day, time) }

    /// nil when `text` is neither, or leaves something open, such as the year. `order`: how a day is written where the field
    /// is, which tells what "05/07/2027" means.
    init?(_ text: String, order: [DatePart]) {
        var rest = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !rest.isEmpty, rest.count <= 60, let (time, range) = Self.time(in: rest) else { return nil }
        self.time = time
        if let range { rest.removeSubrange(range) }
        rest = rest.trimmingCharacters(in: .whitespaces.union(CharacterSet(charactersIn: ",;")))
        // "2027-07-05T14:30": what is left ends with the "T".
        if time != nil, rest.last == "T", rest.dropLast().last?.isNumber == true { rest.removeLast() }
        if !rest.isEmpty {
            guard let day = Self.day(in: rest, order: order) else { return nil }
            self.day = day
        }
        guard day != nil || time != nil else { return nil }
    }

    /// The time in `text` and where it stands. (nil, nil) when it names none, nil when it names one that does not exist.
    private static func time(in text: String) -> (time: Time?, range: Range<String.Index>?)? {
        let half = /(?i)\b(\d{1,2})(?:[:.](\d{2}))?(?::(\d{2}))?\s*([ap])\.?\s?m\b\.?/
        if let found = text.firstMatch(of: half) {
            guard let hour = Int(found.1), (1...12).contains(hour) else { return nil }
            let isLate = found.4.lowercased() == "p"
            return checked(Time(hour: hour % 12 + (isLate ? 12 : 0), minute: found.2.flatMap { Int($0) } ?? 0, second: found.3.flatMap { Int($0) } ?? 0), found.range)
        }
        // A web page's own way of writing may end with parts of a second and the zone.
        guard let found = text.firstMatch(of: /(\d{1,2}):(\d{2})(?::(\d{2})(?:\.\d+)?)?Z?(?![\d:])/) else { return (nil, nil) }
        return checked(Time(hour: Int(found.1) ?? 99, minute: Int(found.2) ?? 99, second: found.3.flatMap { Int($0) } ?? 0), found.range)
    }

    private static func checked(_ time: Time, _ range: Range<String.Index>) -> (time: Time?, range: Range<String.Index>?)? {
        (0...23).contains(time.hour) && (0...59).contains(time.minute) && (0...59).contains(time.second) ? (time, range) : nil
    }

    private static func day(in text: String, order: [DatePart]) -> Day? {
        if let found = text.wholeMatch(of: /(\d{1,4})\s?[-\/.\s]\s?(\d{1,2})\s?[-\/.\s]\s?(\d{1,4})\.?/) {
            let (a, b, c) = (Int(found.1) ?? 0, Int(found.2) ?? 0, Int(found.3) ?? 0)
            if found.1.count == 4, found.3.count <= 2 { return existing(a, b, c) }
            guard found.3.count == 4, found.1.count <= 2 else { return nil }
            let dayFirst = (order.firstIndex(of: .day) ?? 0) < (order.firstIndex(of: .month) ?? 1)
            return dayFirst ? existing(c, b, a) ?? existing(c, a, b) : existing(c, a, b) ?? existing(c, b, a)
        }
        // With the month as a word. macOS would fill in a year that is not there.
        guard text.contains(where: \.isLetter), text.contains(/\b\d{4}\b/),
              let detector = try? NSDataDetector(types: NSTextCheckingResult.CheckingType.date.rawValue),
              let found = detector.firstMatch(in: text, range: NSRange(text.startIndex..., in: text)), let date = found.date else { return nil }
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = found.timeZone ?? .current
        let parts = calendar.dateComponents([.year, .month, .day], from: date)
        guard let year = parts.year, text.contains(String(year)), let month = parts.month, let day = parts.day, text.contains(String(day)) else { return nil }
        return existing(year, month, day)
    }

    private static func existing(_ year: Int, _ month: Int, _ day: Int) -> Day? {
        let parts = DateComponents(calendar: Calendar(identifier: .gregorian), year: year, month: month, day: day)
        return (1...9999).contains(year) && parts.isValidDate ? Day(year: year, month: month, day: day) : nil
    }

    /// "2027-07-05 14:30", which is also how it can be written into the field again.
    var text: String {
        [day.map { String(format: "%04d-%02d-%02d", $0.year, $0.month, $0.day) }, time.map { String(format: "%02d:%02d", $0.hour, $0.minute) + ($0.second > 0 ? String(format: ":%02d", $0.second) : "") }]
            .compactMap { $0 }.joined(separator: " ")
    }
}

/// One of the small boxes that a field for a date or a time is made of.
enum DatePart: Equatable, Sendable {
    case year, month, day, hour, minute, second
    /// Morning or afternoon.
    case half
}

/// A field for a date or a time. A browser makes it of one small box for each part, and none of them tells which part it is
/// other than in the language of the browser.
enum DateField {
    static let role = "AXDateTimeArea"
    static let keyboardMs = 150, takesMs = 150, tellsMs = 400

    static func isOne(role: String) -> Bool { TargetResolver.normalizedRole(role) == "datetimearea" }

    /// How a day is written in `language`: which part comes first, second and third.
    static func order(in language: String = Locale.preferredLanguages.first ?? "en-US") -> [DatePart] {
        var order: [DatePart] = []
        for letter in DateFormatter.dateFormat(fromTemplate: "yMd", options: 0, locale: Locale(identifier: language)) ?? "" {
            let part: DatePart? = switch letter { case "y": .year; case "M", "L": .month; case "d": .day; default: nil }
            if let part, !order.contains(part) { order.append(part) }
        }
        return order.count == 3 ? order : [.month, .day, .year]
    }

    /// The orders to try, the likely one first. The browser can be in another language than the Mac.
    static func orders(likely: [DatePart]) -> [[DatePart]] {
        [likely] + [[.month, .day, .year], [.day, .month, .year], [.year, .month, .day]].filter { $0 != likely }
    }

    /// What each box is for. `isHalf`: for every box, whether it holds a word like "PM" and no number. nil when no date or
    /// time is made of such boxes, or when `wanted` has nothing for them.
    static func parts(isHalf: [Bool], wanted: WrittenDate, order: [DatePart]) -> [DatePart]? {
        let numbers = isHalf.count { !$0 }
        guard isHalf.count - numbers <= 1 else { return nil }
        let hasHalf = numbers < isHalf.count, clock: [DatePart] = [.hour, .minute, .second]
        var kinds: [DatePart]
        switch numbers {
        case 2 where wanted.time != nil: kinds = Array(clock.prefix(2))
        case 3 where !hasHalf && wanted.day != nil: kinds = order
        case 3 where hasHalf && wanted.time != nil || (wanted.time?.second ?? 0) > 0: kinds = clock
        case 5, 6: kinds = order + clock.prefix(numbers - 3)
        default: return nil
        }
        // In some languages the half of the day stands before the hour.
        return isHalf.map { $0 ? .half : kinds.removeFirst() }
    }

    /// What is typed into the box for `part`. nil when `wanted` says nothing about it. The half of the day is not typed.
    static func number(_ part: DatePart, of wanted: WrittenDate, hasHalf: Bool) -> Int? {
        switch part {
        case .year: wanted.day?.year
        case .month: wanted.day?.month
        case .day: wanted.day?.day
        case .hour: wanted.time.map { hasHalf ? ($0.hour % 12 == 0 ? 12 : $0.hour % 12) : $0.hour }
        case .minute: wanted.time?.minute
        case .second: wanted.time?.second
        case .half: wanted.time.map { $0.hour < 12 ? 0 : 1 }
        }
    }

    static func digits(_ number: Int, for part: DatePart) -> String { String(format: part == .year ? "%04d" : "%02d", number) }

    /// What the field holds. An empty one says that it holds today, and only its boxes tell that nothing is in them.
    /// `boxes`: the numbers in them, without the half of the day.
    static func held(_ date: Date, boxes: [Int], zone: TimeZone = .gmt) -> WrittenDate? {
        let all = whole(date, zone: zone)
        guard let day = all.day, let time = all.time else { return nil }
        let ofDay = [day.year, day.month, day.day], hours = [time.hour, time.hour % 12 == 0 ? 12 : time.hour % 12]
        func isTime(_ boxes: ArraySlice<Int>) -> Bool { boxes.count >= 2 && hours.contains(boxes[boxes.startIndex]) && boxes[boxes.startIndex + 1] == time.minute }
        // A time without a day belongs to the first day that computers count.
        let isTimeOnly = ofDay == [1970, 1, 1]
        switch boxes.count {
        case 3 where boxes.sorted() == ofDay.sorted(): return WrittenDate(day: day)
        case 2, 3: return isTimeOnly && isTime(boxes[...]) ? WrittenDate(time: time) : nil
        case 5, 6: return boxes.prefix(3).sorted() == ofDay.sorted() && isTime(boxes[3...]) ? WrittenDate(day: day, time: time) : nil
        default: return nil
        }
    }

    static func whole(_ date: Date, zone: TimeZone) -> WrittenDate {
        let now = Calendar(identifier: .gregorian).dateComponents(in: zone, from: date)
        return WrittenDate(
            day: .init(year: now.year ?? 0, month: now.month ?? 0, day: now.day ?? 0),
            time: .init(hour: now.hour ?? 0, minute: now.minute ?? 0, second: now.second ?? 0)
        )
    }

    static func notADateDetail(_ what: String, _ text: String) -> String {
        "\(what) takes a full date or time, such as 2027-03-04 or 14:30, so \"\(text.prefix(60))\" was not typed."
    }

    static func detail(_ what: String, wanted: WrittenDate, holds: WrittenDate?) -> (ok: Bool, detail: String) {
        guard let holds else { return (false, "\(what) is not complete after \(wanted.text). It may want a date and a time, such as 2027-03-04 14:30.") }
        // It may hold more or less than was written: a day has no time, and a time without seconds has none.
        let isDay = holds.day.flatMap { held in wanted.day.map { held == $0 } } ?? true
        let isTime = holds.time.flatMap { held in wanted.time.map { held.hour == $0.hour && held.minute == $0.minute && [0, $0.second].contains(held.second) } } ?? true
        let ok = isDay && isTime
        return ok ? (true, "\(what) now holds \(holds.text)") : (false, "\(what) did not take \(wanted.text): it now holds \(holds.text).")
    }
}

extension AccessibilityEngine {
    /// The small boxes of a date field, from left to right.
    private func boxes(of field: AXUIElement) -> [AXUIElement] {
        var found: [AXUIElement] = [], level = [field]
        for _ in 0..<4 where found.isEmpty && !level.isEmpty {
            level = level.flatMap { el -> [AXUIElement] in
                var raw: CFTypeRef?
                guard AXUIElementCopyAttributeValue(el, kAXChildrenAttribute as CFString, &raw) == .success else { return [] }
                return Array((raw as? [AXUIElement] ?? []).prefix(12))
            }
            for el in level { AXUIElementSetMessagingTimeout(el, 0.1) }
            found = level.filter { stringAttr($0, kAXRoleAttribute) == kAXIncrementorRole as String }
        }
        return found
    }

    private func number(in box: AXUIElement) -> Int? {
        var raw: CFTypeRef?
        guard AXUIElementCopyAttributeValue(box, kAXValueAttribute as CFString, &raw) == .success else { return nil }
        return (raw as? NSNumber)?.intValue
    }

    private func isHalf(_ box: AXUIElement) -> Bool { stringAttr(box, kAXValueDescriptionAttribute)?.contains(where: \.isNumber) == false }

    private func dateValue(_ field: AXUIElement) -> Date? {
        var raw: CFTypeRef?
        guard AXUIElementCopyAttributeValue(field, kAXValueAttribute as CFString, &raw) == .success else { return nil }
        return raw as? Date
    }

    /// What a date field holds. nil when it is empty or does not tell. A page has no time zone. An app uses the Mac's, and its
    /// field has no boxes to read and is never empty.
    func dateHeld(in field: AXUIElement) -> WrittenDate? {
        guard let date = dateValue(field) else { return nil }
        let boxes = boxes(of: field)
        if boxes.isEmpty { return DateField.whole(date, zone: .current) }
        return DateField.held(date, boxes: boxes.filter { !isHalf($0) }.map { number(in: $0) ?? 0 })
    }

    /// The date field that has the keyboard in one of its boxes, or as a whole.
    func dateFieldWithKeyboard() -> AXUIElement? {
        guard var el = focused() else { return nil }
        for _ in 0..<5 {
            let role = stringAttr(el, kAXRoleAttribute)
            if role == DateField.role { return el }
            guard role == kAXIncrementorRole as String || role == kAXGroupRole as String else { return nil }
            var raw: CFTypeRef?
            guard AXUIElementCopyAttributeValue(el, kAXParentAttribute as CFString, &raw) == .success, let parent = Self.asAXElement(raw) else { return nil }
            AXUIElementSetMessagingTimeout(parent, 0.1)
            el = parent
        }
        return nil
    }

    /// Typed text that is meant for the date field with the keyboard. nil when the keyboard is elsewhere, or the text is no
    /// whole date or time, such as a single part of it.
    func typeDate(_ text: String) -> (ok: Bool, detail: String)? {
        guard let field = dateFieldWithKeyboard(), WrittenDate(text, order: DateField.order()) != nil else { return nil }
        return writeDate(text, in: field, what: TargetResolver.describe(role: DateField.role, title: stringAttr(field, kAXTitleAttribute) ?? ""))
    }

    /// Puts a date or a time into `field`, whose app is in front. The field then says itself what it holds: some say yes to
    /// a value and leave everything as it was.
    func writeDate(_ text: String, in field: AXUIElement, what: String) -> (ok: Bool, detail: String) {
        let likely = DateField.order()
        guard let wanted = WrittenDate(text, order: likely) else { return (false, DateField.notADateDetail(what, text)) }
        InputClock.noteInput()
        let boxes = boxes(of: field)
        guard !boxes.isEmpty else { return writeNativeDate(wanted, in: field, what: what) }
        let halves = boxes.map(isHalf), hasHalf = halves.contains(true)
        for order in DateField.orders(likely: likely) {
            guard let parts = DateField.parts(isHalf: halves, wanted: wanted, order: order) else { return (false, DateField.notADateDetail(what, text)) }
            let isIn = zip(boxes, parts).allSatisfy { box, part in
                guard let number = DateField.number(part, of: wanted, hasHalf: hasHalf) else { return true }
                return part == .half ? choose(half: number, in: box) : type(DateField.digits(number, for: part), number, in: box)
            }
            if InputInjector.shared.isSecureInputActive() { return (false, "Paused: macOS Secure Input active") }
            let isRight = { DateField.detail(what, wanted: wanted, holds: self.dateHeld(in: field)).ok }
            if isIn, waits(DateField.tellsMs, for: isRight) { break }
            // Without a day there is no order that could be wrong.
            if wanted.day == nil || !parts.contains(.day) { break }
        }
        return DateField.detail(what, wanted: wanted, holds: dateHeld(in: field))
    }

    private func bring(keyboardTo box: AXUIElement) -> Bool {
        AXUIElementSetAttributeValue(box, kAXFocusedAttribute as CFString, kCFBooleanTrue)
        return waits(DateField.keyboardMs) { self.focused().map { CFEqual($0, box) } == true }
    }

    /// A box can lose a digit that comes while it is getting the keyboard, so it is asked, and typed into once more.
    private func type(_ digits: String, _ number: Int, in box: AXUIElement) -> Bool {
        for _ in 0..<2 {
            guard bring(keyboardTo: box) else { continue }
            InputInjector.shared.typeText(digits, keyByKey: true)
            if waits(DateField.takesMs, for: { self.number(in: box) == number }) { return true }
        }
        return false
    }

    /// "AM" and "PM" have other names in other languages, but an arrow key always goes to the other one.
    private func choose(half: Int, in box: AXUIElement) -> Bool {
        guard bring(keyboardTo: box) else { return false }
        for _ in 0..<3 where number(in: box) != half {
            let before = number(in: box)
            _ = InputInjector.shared.pressKey("up")
            _ = waits(DateField.takesMs) { self.number(in: box) != before }
        }
        return number(in: box) == half
    }

    /// An app's own field takes the date as a whole. What was not named stays as it is.
    private func writeNativeDate(_ wanted: WrittenDate, in field: AXUIElement, what: String) -> (ok: Bool, detail: String) {
        var parts = Calendar(identifier: .gregorian).dateComponents([.year, .month, .day, .hour, .minute, .second], from: dateValue(field) ?? Date())
        if let day = wanted.day { (parts.year, parts.month, parts.day) = (day.year, day.month, day.day) }
        if let time = wanted.time { (parts.hour, parts.minute, parts.second) = (time.hour, time.minute, time.second) }
        guard let date = Calendar(identifier: .gregorian).date(from: parts) else { return (false, DateField.notADateDetail(what, wanted.text)) }
        AXUIElementSetAttributeValue(field, kAXValueAttribute as CFString, date as CFDate)
        guard waits(DateField.takesMs, for: { self.dateValue(field).map { abs($0.timeIntervalSince(date)) < 60 } == true }) else {
            return (false, "\(what) did not take \(wanted.text). Click its parts and type them one by one.")
        }
        return (true, "\(what) now holds \(wanted.text)")
    }
}
