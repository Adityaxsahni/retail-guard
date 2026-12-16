"""NLP for the security system (NLP course parts, reused from Step 7):

  1. incident_text(): natural-language alert for a security incident, in
     English, Hindi (Devanagari) or Hinglish, using Step 7's clock/plural rules.
  2. parse_search() / search(): plain-language search over security_incidents,
     e.g. "open concealment alerts on floor 1 today", "kitne damage alerts kal",
     "escalated incidents last 7 days", "customer C-1003". Uses Step 7's time
     parser (nlp/timeparse.py) and fuzzy keyword spelling correction.

Wording rules: never an accusation ("may have", "please review the clip"),
the customer is their pass code, and the text says the POS is on HOLD for a
staff decision, never that anyone is "caught".
"""
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

from .alerts import clock
from .timeparse import when

try:
    from rapidfuzz import fuzz, process
except ImportError:      # pragma: no cover
    fuzz = process = None

TZ = ZoneInfo("Asia/Kolkata")
LANGS = ("en", "hi", "hinglish")

BEHAVIOR_WORDS = {
    "CONCEALMENT": {"en": "may have hidden an item (pocket or bag)", "hi": "ने शायद कोई सामान छुपाया (जेब या बैग में)",
                    "hinglish": "ne shayad koi item chhupaya (jeb ya bag mein)"},
    "DAMAGE": {"en": "may have torn or damaged merchandise", "hi": "ने शायद कपड़ा/सामान फाड़ा या खराब किया",
               "hinglish": "ne shayad kapda/saamaan phaada ya kharab kiya"},
    "UNSCANNED": {"en": "has items in the virtual cart that were not scanned",
                  "hi": "की वर्चुअल कार्ट में कुछ सामान स्कैन नहीं हुआ", "hinglish": "ki virtual cart mein kuch items scan nahi hue"},
    "MANUAL": {"en": "was flagged by staff", "hi": "को स्टाफ ने फ़्लैग किया", "hinglish": "ko staff ne flag kiya"},
}


def _local(dt):
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(TZ)


def incident_text(inc, lang="en", camera=None, customer_code=None, locked=None):
    """inc: SecurityIncident (or a dict with the same keys)."""
    g = (lambda k: inc.get(k)) if isinstance(inc, dict) else (lambda k: getattr(inc, k, None))
    who_code = customer_code or (g("customer").external_code if not isinstance(inc, dict) and g("customer") else None)
    t = _local(g("event_at"))
    where = None
    if camera is None and not isinstance(inc, dict):
        camera = g("camera")
    if camera is not None:
        where = (camera.floor, camera.section) if not isinstance(camera, dict) else (camera["floor"], camera["section"])
    conf = round(100 * float(g("confidence") or 0))
    what = BEHAVIOR_WORDS.get(g("behavior_type"), BEHAVIOR_WORDS["MANUAL"])[lang]
    if lang == "en":
        who = f"Customer {who_code}" if who_code else f"A shopper (track {g('track_id')}, not linked to a pass yet)"
        s = f"{who} {what}"
        if where:
            s += f" on floor {where[0]}, {where[1]}"
        s += f" at {clock(t, 'en')} (model confidence {conf}%)."
        if locked:
            s += " Their checkout is on HOLD until staff review the clip."
        return s + " Please review the 10-second clip before deciding."
    if lang == "hi":
        who = f"ग्राहक {who_code}" if who_code else f"एक ग्राहक (ट्रैक {g('track_id')})"
        s = f"{clock(t, 'hi')}, " + (f"फ़्लोर {where[0]}, {where[1]} में " if where else "") + f"{who} {what}"
        s += f" (भरोसा {conf}%)।"
        if locked:
            s += " स्टाफ के फ़ैसले तक बिलिंग होल्ड पर है।"
        return s + " कृपया फ़ैसले से पहले 10 सेकंड की क्लिप देखें।"
    who = f"Customer {who_code}" if who_code else f"Ek customer (track {g('track_id')})"
    s = f"{clock(t, 'en')} par" + (f" floor {where[0]}, {where[1]} mein" if where else "") + f" {who} {what}"
    s += f" (confidence {conf}%)."
    if locked:
        s += " Staff decision tak billing HOLD par hai."
    return s + " Decide karne se pehle 10 second ki clip zaroor dekhein."


# ---------------------------------------------------------------- search
KEYWORDS = [
    (r"conceal\w*|hid\w*|hiding|chhupa\w*|chupa\w*|pocket|bag|shoplift\w*|theft|chori", "behavior", "CONCEALMENT"),
    (r"tear\w*|torn|damage\w*|rip\w*|phaad\w*|fad\w*|kharab", "behavior", "DAMAGE"),
    (r"unscanned|not scanned|scan nahi|missed scan", "behavior", "UNSCANNED"),
    (r"manual\w*", "behavior", "MANUAL"),
    (r"open|pending|unresolved|new|baaki|active", "status", "OPEN"),
    (r"resolved|closed|cleared|done|false alarms?|false positives?", "status", "RESOLVED"),
    (r"escalated|confirmed|escalate", "status", "ESCALATED"),
    (r"how many|count|number of|kitne|kitni|total", "op", "count"),
    (r"high|serious", "severity", "HIGH"),
    (r"locked|lock|hold|blocked", "locked", True),
]
FLOOR = re.compile(r"\b(?:floor|fl|manzil)\s*#?\s*(\w+)|\b(ground|first|second|third)\s+floor\b")
CUSTOMER = re.compile(r"\b(c-?\d{3,6}|cust(?:omer)?\s*[:#]?\s*([a-z]-?\d+|\d+))\b")
CAMERA = re.compile(r"\b(cam[-\w]*\d\w*)\b")
WORDNUM = {"ground": "G", "first": "1", "second": "2", "third": "3"}
VOCAB = ["concealment", "concealed", "hidden", "damage", "damaged", "tearing", "unscanned", "escalated", "resolved",
         "pending", "incidents", "alerts", "yesterday", "today", "customer", "floor", "locked"]


@dataclass
class Search:
    text: str
    behaviors: set = field(default_factory=set)
    statuses: set = field(default_factory=set)
    severity: str = None
    floor: str = None
    section: str = None
    customer: str = None
    camera: str = None
    locked: bool = False
    op: str = "list"
    start: datetime = None
    end: datetime = None
    when_label: str = "all dates"
    corrections: dict = field(default_factory=dict)

    def understood(self):
        parts = [("count of " if self.op == "count" else "") + (" or ".join(sorted(self.statuses)).lower() + " " if self.statuses else "")
                 + ("/".join(sorted(self.behaviors)).lower() if self.behaviors else "all") + " incidents"]
        if self.severity:
            parts.append(f"severity {self.severity.lower()}")
        if self.floor:
            parts.append(f"floor {self.floor}")
        if self.section:
            parts.append(f"section ~ '{self.section}'")
        if self.camera:
            parts.append(f"camera {self.camera}")
        if self.customer:
            parts.append(f"customer {self.customer}")
        if self.locked:
            parts.append("that put a POS hold")
        parts.append(self.when_label)
        s = ", ".join(parts)
        if self.corrections:
            s += " (spelling: " + ", ".join(f"{a}->{b}" for a, b in self.corrections.items()) + ")"
        return s


def _correct(s):
    fixes, out = {}, []
    for w in s.split():
        if process and len(w) >= 5 and w.isalpha() and w not in VOCAB:
            best = process.extractOne(w, VOCAB, scorer=fuzz.ratio, score_cutoff=80)
            if best and best[0] != w:
                fixes[w] = best[0]
                w = best[0]
        out.append(w)
    return " ".join(out), fixes


def parse_search(text, now=None, sections=()):
    """Question -> Search slots. `sections` = known store section names (matched fuzzily)."""
    now_local = (now or datetime.now(TZ)).astimezone(TZ).replace(tzinfo=None)
    s = text.lower().replace("?", " ").replace(",", " ")
    s, fixes = _correct(s)
    q = Search(text=text, corrections=fixes)
    m = CUSTOMER.search(s)
    if m:
        code = m.group(2) or m.group(1)
        code = code.upper()
        if code.isdigit():
            code = f"C-{code}"
        elif re.fullmatch(r"[A-Z]\d+", code):
            code = code[0] + "-" + code[1:]
        q.customer = code
        s = s[:m.start()] + " " + s[m.end():]
    m = CAMERA.search(s)
    if m:
        q.camera = m.group(1).upper()
        s = s.replace(m.group(0), " ")
    m = FLOOR.search(s)
    if m:
        q.floor = (m.group(1) or WORDNUM.get(m.group(2), m.group(2))).upper()
        if q.floor in WORDNUM:
            q.floor = WORDNUM[q.floor.lower()]
        s = s[:m.start()] + " " + s[m.end():]
    win, s = when(s, now_local)
    if win.start is not None:
        q.start = win.start.replace(tzinfo=TZ).astimezone(timezone.utc)
    if win.end is not None:
        q.end = win.end.replace(tzinfo=TZ).astimezone(timezone.utc)
    q.when_label = win.label
    for pat, slot, val in KEYWORDS:
        rx = re.compile(rf"\b(?:{pat})\b")
        if rx.search(s):
            if slot == "behavior":
                q.behaviors.add(val)
            elif slot == "status":
                q.statuses.add(val)
            elif slot == "op":
                q.op = "count"
            elif slot == "severity":
                q.severity = val
            elif slot == "locked":
                q.locked = True
            s = rx.sub(" ", s)
    if sections and process:
        rest = " ".join(w for w in s.split() if len(w) > 3 and w not in ("incidents", "alerts", "show", "list", "with"))
        if rest:
            best = process.extractOne(rest, list(sections), scorer=fuzz.partial_ratio, score_cutoff=85)
            if best:
                q.section = best[0]
    return q


def search(db, text, now=None, limit=200):
    """Run a plain-language search. -> dict(text, understood, count, incident_ids)."""
    import sqlalchemy as sa
    from server.models import Camera, Customer, PosLock, SecurityIncident as I

    sections = [r[0] for r in db.execute(sa.select(Camera.section).distinct())]
    q = parse_search(text, now, sections)
    stmt = sa.select(I.id).outerjoin(Camera, I.camera_id == Camera.id).outerjoin(Customer, I.customer_id == Customer.id)
    if q.behaviors:
        stmt = stmt.where(I.behavior_type.in_(q.behaviors))
    if q.statuses:
        stmt = stmt.where(I.status.in_(q.statuses))
    if q.severity:
        stmt = stmt.where(I.severity == q.severity)
    if q.floor:
        stmt = stmt.where(sa.func.upper(Camera.floor) == q.floor)
    if q.section:
        stmt = stmt.where(Camera.section == q.section)
    if q.camera:
        stmt = stmt.where(sa.func.upper(Camera.code).like(f"%{q.camera}%"))
    if q.customer:
        stmt = stmt.where(Customer.external_code == q.customer)
    if q.start:
        stmt = stmt.where(I.event_at >= q.start)
    if q.end:
        stmt = stmt.where(I.event_at < q.end)
    if q.locked:
        stmt = stmt.where(sa.exists().where(PosLock.incident_id == I.id))
    ids = [r[0] for r in db.execute(stmt.order_by(I.event_at.desc()).limit(limit))]
    n = len(ids)
    what = (" or ".join(sorted(q.statuses)).lower() + " " if q.statuses else "") + \
           ("/".join(b.lower() for b in sorted(q.behaviors)) + " " if q.behaviors else "")
    if n == 0:
        answer = f"No {what}incidents found ({q.when_label})."
    else:
        answer = f"{n} {what}incident{'s' if n != 1 else ''} ({q.when_label})."
    return {"text": answer, "understood": "I read this as: " + q.understood(), "count": n,
            "incident_ids": [] if q.op == "count" and n > 50 else ids}
