"""Step 7 alert text and incident reports (natural-language generation from the
Step 6 `checks` rows: template sentences with plural, list and time rules).

    from nlp.alerts import write_alert, incident_report
    write_alert(row)                      # English, as stored in checks.alert_text
    write_alert(row, lang="hi")           # Hindi (Devanagari), for staff phones
    write_alert(row, lang="hinglish")     # Hindi in Latin letters
    python -m nlp.report 3                # incident report for check 3, see nlp/report.py

`row` is a `checks` row (from the database or checks.json) or the dict Step 6
builds before saving. It reads only the row and its `details` JSON, so it
works the same for old checks and for Step 8's API.

Wording rules (privacy and fairness, same as Step 6):
  * the customer is "Customer 14", a temporary number for this video only;
  * "may", "possibly", "please check": never an accusation;
  * every alert ends by sending staff to the clip; nothing happens automatically.
"""
import json
from datetime import datetime, timedelta

from .lexicon import load_lexicon
from .ner import canonical, parse

LANGS = ("en", "hi", "hinglish")


# ---------------------------------------------------------------- small helpers
def _dt(v):
    if v is None or isinstance(v, datetime):
        return v
    return datetime.fromisoformat(str(v))


def clock(dt, lang="en"):
    """17:42 -> '5:42 pm' / 'शाम 5:42 बजे'."""
    h = dt.hour % 12 or 12
    if lang == "hi":
        part = "सुबह" if 5 <= dt.hour < 12 else "दोपहर" if dt.hour < 16 else "शाम" if dt.hour < 20 else "रात"
        if dt.hour < 5:
            part = "रात"
        return f"{part} {h}:{dt.minute:02d} बजे"
    return f"{h}:{dt.minute:02d} {'am' if dt.hour < 12 else 'pm'}"


def join(words, lang="en"):
    words = [w for w in words if w]
    if len(words) <= 1:
        return "".join(words)
    last = {"en": "and", "hi": "और", "hinglish": "aur"}[lang]
    return ", ".join(words[:-1]) + f" {last} " + words[-1]


def count(n, lang="en"):
    if lang == "hi":
        return f"{n} सामान"
    return f"{n} item" + ("" if n == 1 else "s")


def _details(row):
    d = row.get("details") or {}
    return d if isinstance(d, dict) else json.loads(d)


def item_name(label, lex=None):
    """Camera label -> words for an alert, or None when the camera cannot say."""
    lex = lex or load_lexicon()
    p = parse(label or "", lex)
    if p.generic:
        return None
    if p.container:
        return f"a {label.strip().lower()}"
    return canonical(label, lex)


class _Ctx:
    def __init__(self, row, lang):
        self.row, self.lang, self.lex = row, lang, load_lexicon()
        self.d = _details(row)
        self.start = _dt(self.d.get("start"))
        self.items = {i["item_no"]: i for i in self.d.get("items", [])}

    def at(self, t):
        if t is None or self.start is None:
            return None
        return clock(self.start + timedelta(seconds=float(t)), self.lang)

    def describe(self, item_no, hidden=False):
        """'Good Day, picked 5:41 pm' / 'Good Day, शाम 5:41 बजे उठाया'"""
        it = self.items.get(item_no) or {}
        name = item_name(it.get("label"), self.lex)
        t_pick = self.at(it.get("t_pick")) or it.get("at")
        t_hide = self.at(it.get("t_conceal")) if hidden else None
        L = self.lang
        parts = []
        if t_pick:
            parts.append({"en": f"picked {t_pick}", "hi": f"{t_pick} उठाया", "hinglish": f"{t_pick} uthaya"}[L])
        if t_hide:
            parts.append({"en": f"hidden {t_hide}", "hi": f"{t_hide} छुपाया", "hinglish": f"{t_hide} chhupaya"}[L])
        return ", ".join(([name] if name else []) + parts)

    def describe_all(self, nos, hidden=False):
        return "; ".join(self.describe(n, hidden) for n in nos)

    def billed(self):
        names = []
        for b in self.d.get("bills", []):
            for line in b.get("lines", []):
                q = int(line.get("qty") or 1)
                names.append(canonical(line.get("name", ""), self.lex) + (f" x{q}" if q > 1 else ""))
        return names


# ---------------------------------------------------------------- alert sentence
def write_alert(row, lang="en", with_bill=True):
    if lang not in LANGS:
        raise ValueError(f"lang must be one of {LANGS}")
    c = _Ctx(row, lang)
    d, L = c.d, lang
    cust, kind = row["customer"], row["kind"]
    when = _dt(row.get("event_at"))
    t = clock(when, L) if when else ""
    bills = [b for b in (row.get("bill_nos") or "").split(",") if b]
    bill = f", bill {', '.join(bills)}" if bills else ""
    hi_bill = f", बिल {', '.join(bills)}" if bills else ""
    picked, scanned = row.get("picked", 0), row.get("scanned", 0)
    unscanned, hidden = d.get("unscanned", []), d.get("concealed_unpaid", [])
    weak, hidden_paid = d.get("unconfirmed", []), d.get("concealed_paid", [])
    live = [i for i in d.get("items", []) if i.get("status") in ("in_cart", "concealed")]

    if kind == "no_bill":
        what = c.describe_all([i["item_no"] for i in live], hidden=True)
        return {
            "en": f"Customer {cust} was seen with {count(len(live))} ({what}) and no bill was linked to them by {t}. "
                  f"They may have paid out of camera view or left. Please check the clip.",
            "hi": f"ग्राहक {cust} के पास {count(len(live), 'hi')} दिखा ({what}), पर {t} तक कोई बिल नहीं जुड़ा। "
                  f"हो सकता है उन्होंने कैमरे से बाहर पैसे दिए हों या चले गए हों। कृपया क्लिप देखें।",
            "hinglish": f"Customer {cust} ke paas {count(len(live))} dikha ({what}), par {t} tak koi bill nahi juda. "
                        f"Ho sakta hai camera ke bahar pay kiya ho ya chale gaye hon. Clip dekhein.",
        }[L]

    head = {
        "en": f"Customer {cust} picked {count(picked)} and scanned {scanned} at {t}{' (' + bill[2:] + ')' if bill else ''}.",
        "hi": f"ग्राहक {cust} ने {count(picked, 'hi')} {'उठाया' if picked == 1 else 'उठाए'} और "
              f"{scanned} स्कैन {'हुआ' if scanned == 1 else 'हुए'} ({t}{hi_bill})।",
        "hinglish": f"Customer {cust} ne {count(picked)} {'uthaya' if picked == 1 else 'uthaye'} aur {scanned} scan "
                    f"{'hua' if scanned == 1 else 'hue'}, {t} par{' (' + bill[2:] + ')' if bill else ''}.",
    }[L]
    if kind == "ok":
        s = head + {"en": " No issue.", "hi": " कोई समस्या नहीं।", "hinglish": " Koi dikkat nahi."}[L]
        if hidden_paid:
            n = len(hidden_paid)
            s += {"en": f" {count(n)} went into a bag or pocket but {'was' if n == 1 else 'were'} billed.",
                  "hi": f" {count(n, 'hi')} बैग या जेब में गया, पर बिल में है।",
                  "hinglish": f" {count(n)} bag ya jeb mein gaya, par bill mein hai."}[L]
        return s

    parts = []
    if hidden:
        n, what = len(hidden), c.describe_all(hidden, hidden=True)
        parts.append({"en": f"{count(n)} may have gone into a bag or pocket without being billed ({what}).",
                      "hi": f"{count(n, 'hi')} शायद बैग या जेब में गया और बिल में नहीं है ({what})।",
                      "hinglish": f"{count(n)} shayad bag ya jeb mein gaya aur bill mein nahi hai ({what})."}[L])
    if unscanned:
        n = len(unscanned)
        named = [c.describe(i) for i in unscanned if item_name(c.items.get(i, {}).get("label"), c.lex)]
        if len(named) == n:                     # the camera knows which product: name it
            what = "; ".join(named)
        else:                                   # "product" label: cannot say which one, give pick times
            what = None
        if what:
            parts.append({"en": f"{count(n)} may not have been scanned ({what}).",
                          "hi": f"{count(n, 'hi')} शायद स्कैन नहीं हुआ ({what})।",
                          "hinglish": f"{count(n)} shayad scan nahi hua ({what})."}[L])
        else:
            parts.append({"en": f"{count(n)} may not have been scanned (the camera cannot tell which one).",
                          "hi": f"{count(n, 'hi')} शायद स्कैन नहीं हुआ (कैमरा नहीं बता सकता कौन सा)।",
                          "hinglish": f"{count(n)} shayad scan nahi hua (camera nahi bata sakta kaunsa)."}[L])
    if weak:
        n, what = len(weak), c.describe_all(weak)
        parts.append({"en": f"{n} more {'item is' if n == 1 else 'items are'} suggested by hand movement only, "
                            f"product not seen ({what}).",
                      "hi": f"{count(n, 'hi')} सिर्फ़ हाथ की हरकत से लगा, सामान दिखा नहीं ({what})।",
                      "hinglish": f"{count(n)} sirf haath ki harkat se laga, item dikha nahi ({what})."}[L])
    s = " ".join([head] + parts)
    billed = c.billed()
    if with_bill and billed:
        s += {"en": f" Billed: {join(billed)}.", "hi": f" बिल में: {join(billed, 'hi')}।",
              "hinglish": f" Bill mein: {join(billed, 'hinglish')}."}[L]
    s += {"en": " Please check the clip before doing anything.",
          "hi": " कुछ भी करने से पहले कृपया क्लिप देखें।",
          "hinglish": " Kuch bhi karne se pehle clip zaroor dekhein."}[L]
    return s


def writer(lang="en"):
    """For Step 6: run(..., writer=writer('hi')) stores alerts in that language."""
    return lambda row: write_alert(row, lang)


# ---------------------------------------------------------------- incident report
def incident_report(row, video=None):
    """Markdown incident report for one check (English). video: videos row (name, camera) or None."""
    c = _Ctx(row, "en")
    d = c.d
    L = [f"# Incident report: check {row.get('id', '?')}", ""]
    vname = f"{video['name']} ({video.get('camera') or 'camera ?'})" if video else "unknown video"
    when = _dt(row.get("event_at"))
    L += [f"* **When:** {when:%d %b %Y}, {clock(when)}" if when else "* **When:** unknown",
          f"* **Video:** {vname}",
          f"* **Customer:** temporary number {row['customer']} (valid for this video only; no face or name is stored)",
          f"* **Result:** {row['kind']}, severity **{row['severity']}**",
          f"* **Staff decision:** {row.get('status', 'pending')}"
          + (f" by {row['decided_by']} at {row['decided_at']}" if row.get("decided_by") else "")
          + (f". Note: {row['staff_note']}" if row.get("staff_note") else ""),
          "", "## Summary", "", write_alert(row, "en"), ""]
    # timeline
    ev = []
    for it in d.get("items", []):
        name = item_name(it.get("label"), c.lex) or "an item"
        how = {"track": "product seen", "pose": "hand movement only", "track+pose": "product and hand movement"}
        ev_str = how.get("+".join(it.get("evidence") or []), "+".join(it.get("evidence") or []))
        for key, what in (("t_pick", "picked"), ("t_putback", "put back"), ("t_conceal", "into bag or pocket")):
            if it.get(key) is not None:
                ev.append((float(it[key]), c.at(it[key]) or f"{it[key]:.0f}s",
                           f"item {it['item_no']} ({name}) {what}", ev_str))
    for b in d.get("bills", []):
        bt = _dt(b.get("time"))
        if bt and c.start:
            ev.append(((bt - c.start).total_seconds(), clock(bt), f"bill {b['bill_no']} printed "
                       f"({sum(int(l.get('qty') or 1) for l in b.get('lines', []))} units)", f"linked by {b.get('link')}"))
    if ev:
        L += ["## What the camera saw", "", "| Time | Video (s) | Event | Evidence |", "|---|---|---|---|"]
        for t, clk, what, how in sorted(ev):
            L.append(f"| {clk} | {t:.0f} | {what} | {how} |")
        L.append("")
    # bill
    if d.get("bills"):
        L += ["## Bill", "", "| Bill | Line as printed | Read as | Qty |", "|---|---|---|---|"]
        for b in d["bills"]:
            for line in b.get("lines", []):
                L.append(f"| {b['bill_no']} | {line.get('name')} | {canonical(line.get('name', ''), c.lex)} "
                         f"| {line.get('qty')} |")
            L.append("")
        L.append(f"How the bill was linked to the customer: {'; '.join(b.get('link_note') or b.get('link') or 'unknown' for b in d['bills'])}.")
        L.append("")
    # matching
    if d.get("pairs") or d.get("extra_billed"):
        L += [f"## Cart vs bill (match mode `{d.get('match_mode', '?')}`)", ""]
        for no, name, s in d.get("pairs", []):
            L.append(f"* item {no} ({item_name(c.items.get(no, {}).get('label'), c.lex) or 'unnamed'}) "
                     f"paired with **{name}** (name score {s})")
        for k, what in (("unscanned", "not on the bill"), ("concealed_unpaid", "hidden and not on the bill"),
                        ("unconfirmed", "hand movement only, not on the bill"),
                        ("concealed_paid", "hidden but billed (no issue)")):
            for no in d.get(k, []):
                L.append(f"* item {no}: {what}")
        if d.get("extra_billed"):
            L.append(f"* billed but not seen by the camera (normal): {join(d['extra_billed'])}")
        L.append("")
    L += ["## Evidence", ""]
    if row.get("clip_path"):
        L.append(f"* Clip: `{row['clip_path']}` (heads blurred)")
    if row.get("t_from") is not None:
        L.append(f"* Seconds {row['t_from']:.0f} to {row['t_to']:.0f} of the video")
    if d.get("counter_clip_s"):
        a, b = d["counter_clip_s"]
        L.append(f"* Counter moment: seconds {a:.0f} to {b:.0f}")
    L += ["", "## Notes", "",
          "* This report was written by a program from camera events. It is a request to check, "
          "not a finding: the staff member's decision above is final.",
          "* Camera labels and bill names are matched automatically and can be wrong; the clip is the evidence.",
          "* Data is kept only as long as the shop's retention setting allows (DPDP Act 2023).", ""]
    return "\n".join(L)
