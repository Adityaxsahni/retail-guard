"""Time expressions in shop questions -> a time window (English and Hinglish).

    when("unscanned items today", now)          -> today 00:00 .. tomorrow 00:00
    when("alerts kal shaam", now)               -> yesterday 16:00 .. 20:00
    when("hidden items after 5:40 pm", now)     -> today 17:40 .. tomorrow 00:00
    when("last 2 hours", now), when("this week"), when("on 14 dec"), when("monday morning")

Rules, in plain words (GUESS where marked):
  * "kal" is read as yesterday: questions are about what already happened.
  * a clock time with no am / pm: 1-7 is pm, 8-12 as said (shops open ~8 am). GUESS
  * a clock time with no day means today; "at 5 pm" means 5:00-6:00 pm.
  * morning 6-12, afternoon 12-16, evening 16-20, night 20-24.            GUESS
  * no time words at all: every date (the answer says so).
"""
import re
from dataclasses import dataclass
from datetime import datetime, timedelta

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
PARTS = {"morning": (6, 12), "subah": (6, 12), "afternoon": (12, 16), "dopahar": (12, 16),
         "evening": (16, 20), "shaam": (16, 20), "sham": (16, 20), "night": (20, 24), "raat": (20, 24),
         "rat": (20, 24)}
PART_EN = {"morning": "morning", "subah": "morning", "afternoon": "afternoon", "dopahar": "afternoon",
           "evening": "evening", "shaam": "evening", "sham": "evening", "night": "night", "raat": "night",
           "rat": "night"}
UNITS = {"min": "minutes", "mins": "minutes", "minute": "minutes", "minutes": "minutes",
         "hour": "hours", "hours": "hours", "hr": "hours", "hrs": "hours", "ghanta": "hours", "ghante": "hours",
         "day": "days", "days": "days", "din": "days", "week": "weeks", "weeks": "weeks", "hafta": "weeks",
         "hafte": "weeks"}
T = r"(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm|baje)?"


@dataclass
class Window:
    start: datetime = None
    end: datetime = None
    label: str = "all dates"

    def __contains__(self, t):
        if t is None:
            return self.start is None
        return (self.start is None or t >= self.start) and (self.end is None or t < self.end)


def _clock(h, m, ap):
    h, m = int(h), int(m or 0)
    if ap == "pm" and h < 12:
        h += 12
    elif ap == "am" and h == 12:
        h = 0
    elif ap in (None, "baje") and 1 <= h <= 7:
        h += 12                                   # GUESS: "after 5" in a shop means 5 pm
    return min(h, 23), min(m, 59)


def _fmt(dt):
    h = dt.hour % 12 or 12
    return f"{h}:{dt.minute:02d} {'am' if dt.hour < 12 else 'pm'}"


def when(text, now=None):
    """-> (Window, text with the time words removed)"""
    now = (now or datetime.now()).replace(microsecond=0)
    today = now.replace(hour=0, minute=0, second=0)
    s = " " + text.lower() + " "
    day, span, label = None, None, None          # day: one calendar day; span: (start, end)

    def cut(m):
        nonlocal s
        s = s[:m.start()] + " " + s[m.end():]

    # ---- relative spans
    m = re.search(r"\b(?:last|past|pichhle|pichle|previous)\s+(\d+)\s*([a-z]+)\b", s)
    if m and m.group(2) in UNITS:
        delta = timedelta(**{UNITS[m.group(2)]: int(m.group(1))})
        span, label = (now - delta, now + timedelta(seconds=1)), f"the last {m.group(1)} {UNITS[m.group(2)]}"
        cut(m)
    m = None if span else re.search(r"\b(?:last|past|pichhle|pichle)\s+(hour|ghanta|day|din)\b", s)
    if m:
        delta = timedelta(hours=1) if m.group(1) in ("hour", "ghanta") else timedelta(days=1)
        span, label = (now - delta, now + timedelta(seconds=1)), f"the last {UNITS[m.group(1)][:-1]}"
        cut(m)
    for pat, which in ((r"\b(?:this|is)\s+(?:week|hafte|hafta)\b", "this week"),
                       (r"\b(?:last|pichhle|pichle|previous)\s+(?:week|hafte|hafta)\b", "last week"),
                       (r"\b(?:this|is)\s+(?:month|mahine|mahina)\b", "this month"),
                       (r"\b(?:last|pichhle|pichle|previous)\s+(?:month|mahine|mahina)\b", "last month")):
        m = None if span else re.search(pat, s)
        if m:
            monday = today - timedelta(days=today.weekday())
            first = today.replace(day=1)
            prev_first = (first - timedelta(days=1)).replace(day=1)
            span = {"this week": (monday, today + timedelta(days=1)),
                    "last week": (monday - timedelta(days=7), monday),
                    "this month": (first, today + timedelta(days=1)),
                    "last month": (prev_first, first)}[which]
            label = which
            cut(m)
    # ---- one day
    for pat, back in ((r"\b(?:day before yesterday|parso|parson)\b", 2), (r"\b(?:yesterday|kal|kl)\b", 1),
                      (r"\b(?:today|aaj|aj|tonight|abhi tak)\b", 0)):
        m = re.search(pat, s)
        if m and day is None and span is None:
            day = today - timedelta(days=back)
            label = ["today", "yesterday", "the day before yesterday"][back]
            cut(m)
    if day is None and span is None:
        m = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", s)
        if m:
            day = datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            cut(m)
    if day is None and span is None:
        m = re.search(r"\b(\d{1,2})[/-](\d{1,2})(?:[/-](\d{2,4}))?\b", s)       # 14/12, 14-12-2026 (day first)
        if m and 1 <= int(m.group(2)) <= 12 and 1 <= int(m.group(1)) <= 31:
            y = int(m.group(3)) if m.group(3) else today.year
            y = y + 2000 if y < 100 else y
            day = datetime(y, int(m.group(2)), int(m.group(1)))
            if not m.group(3) and day > today:
                day = day.replace(year=y - 1)
            cut(m)
    if day is None and span is None:
        mon = "|".join(MONTHS)
        m = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({mon})[a-z]*\b(?:\s+(\d{{4}}))?", s) or \
            re.search(rf"\b({mon})[a-z]*\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:\s+(\d{{4}}))?", s)
        if m:
            g = m.groups()
            d_, mo = (g[0], g[1]) if g[0].isdigit() else (g[1], g[0])
            y = int(g[2]) if g[2] else today.year
            try:
                day = datetime(y, MONTHS.index(mo[:3]) + 1, int(d_))
                if not g[2] and day > today:
                    day = day.replace(year=y - 1)
                cut(m)
            except ValueError:
                day = None
    if day is None and span is None:
        m = re.search(r"\b(?:on\s+|last\s+)?(" + "|".join(DAYS) + r")\b", s)
        if m:
            back = (today.weekday() - DAYS.index(m.group(1))) % 7
            day = today - timedelta(days=back)
            cut(m)
    if day is not None and label is None:
        label = f"{day:%d %b %Y}"
    # ---- time of day
    lo = hi = None
    m = re.search(rf"\b(?:between|from)\s+{T}\s*(?:and|to|till|until|-)\s*{T}", s)
    if m:
        a, b = m.group(3), m.group(6)
        if a is None and b in ("am", "pm"):
            a = b                                                  # "between 5 and 6 pm"
        lo, hi = _clock(m.group(1), m.group(2), a), _clock(m.group(4), m.group(5), b)
        cut(m)
    else:
        m = re.search(rf"\b(?:after|since|from|ke baad)\s+{T}", s)
        if m:
            lo = _clock(*m.groups())
            cut(m)
        m = re.search(rf"\b(?:before|until|till|by|se pehle)\s+{T}", s)
        if m:
            hi = _clock(*m.groups())
            cut(m)
        if lo is None and hi is None:
            m = re.search(rf"\b(?:at|around)\s+{T}", s) or re.search(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm|baje)\b", s)
            if m:
                lo = _clock(*m.groups())
                hi = (min(lo[0] + 1, 24), lo[1]) if lo[0] < 23 else (23, 59)
                cut(m)
    part = None
    for w, (a, b) in PARTS.items():
        m = re.search(rf"\b{w}\b", s)
        if m and lo is None and hi is None:
            lo, hi, part = (a, 0), (b, 0), w
            cut(m)
            break

    def at(d, hm):
        return d + timedelta(hours=hm[0], minutes=hm[1])

    if lo or hi:
        base = day or (span[0].replace(hour=0, minute=0, second=0) if span else today)
        if span and (span[1] - span[0]) > timedelta(days=1):
            base = today                       # "this week after 5 pm": keep it simple, today only
        start = at(base, lo) if lo else base
        end = at(base, hi) if hi else base + timedelta(days=1)
        clock_txt = (f"between {_fmt(start)} and {_fmt(end)}" if lo and hi else
                     f"after {_fmt(start)}" if lo else f"before {_fmt(end)}")
        if part:
            clock_txt = PART_EN[part]
        name = label or "today"
        if not name[0].isdigit():
            name += f" ({base:%d %b})"
        return Window(start, end, f"{name}, {clock_txt}"), s.strip()
    if span:
        return Window(span[0], span[1], label), s.strip()
    if day is not None:
        lbl = label if label.startswith("1") or label[0].isdigit() else f"{label} ({day:%d %b})"
        return Window(day, day + timedelta(days=1), lbl), s.strip()
    return Window(), s.strip()
