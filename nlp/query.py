"""Plain-language search over the Step 6 database (NLP Unit 6: question answering).

    from nlp.query import ask
    ans = ask(engine, "unscanned items today")
    print(ans.text); ans.rows                   # sentence + table, for the CLI and Step 8
    python -m nlp.ask "how many alerts yesterday?"

How a question is answered (a small semantic parser, no internet, no LLM):
  1. spelling: unknown words are corrected to the nearest keyword by fuzzy
     ratio (unscaned -> unscanned, concieled -> concealed);
  2. time words -> a time window (nlp/timeparse.py: today, kal shaam, after 5 pm...);
  3. keywords -> slots: what is asked about (items / alerts / bills / a cart /
     customers), what kind (not scanned, hidden, no bill, hand movement only),
     severity, staff status, customer number, bill number, and whether to list,
     count, or group by hour / product;
  4. what is left (e.g. "Good Day") goes through the product NER and is matched
     to camera labels and bill lines with the Step 7 FuzzyMatcher;
  5. the slots become a database query; the answer is a sentence written from
     the result, with the reading of the question shown so a wrong reading is
     easy to spot ("I read this as: ...").

Alerts staff already dismissed as false alarms are left out unless the
question asks for them, and the answer says how many were left out.
"""
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import sqlalchemy as sa

from backend.cart.db import bill_lines, bills, cart_items, checks, videos
from .alerts import clock, item_name, join, write_alert
from .lexicon import load_lexicon
from .matcher import FuzzyMatcher
from .ner import canonical, parse
from .timeparse import when

try:
    from rapidfuzz import fuzz, process
except ImportError:
    fuzz = process = None

# keyword -> slot. Multi-word phrases first. Hinglish included.
PHRASES = [
    # what to do
    (r"how many|how much|number of|count|kitne|kitna|kitni|total", "op", "count"),
    (r"which hour|what time|busiest|peak|by hour|per hour|hourly|kis time|kab sabse", "op", "by_hour"),
    (r"which (?:product|item)s?|what (?:product|item)s?|top (?:product|item)s?|most (?:missed|stolen|hidden)|"
     r"by product|per product|kaunsa saman", "op", "by_product"),
    # kinds of problem
    (r"not scanned|unscanned|not billed|unbilled|unpaid|not paid|missed|skipped|scan nahi|scan nahin|bina scan|"
     r"bill nahi|bill me nahi|bill mein nahi|missing", "kind", "unbilled"),
    (r"went into a bag but (?:was )?(?:paid|billed)|hidden but (?:paid|billed)|paid for", "kind", "hidden_paid"),
    (r"hidden|hide|hid|hiding|concealed|conceal|concealing|bag|pocket|chhupaya|chupaya|chhupa|chupa|chhupaye|"
     r"chupaye|jeb", "kind", "hidden"),
    (r"no bill|without (?:a )?bill|without paying|left without|bina bill|walked out|did ?n.?t pay|never paid|"
     r"never came to the counter", "kind", "no_bill"),
    (r"hand movement|unconfirmed|pose only|not seen", "kind", "weak"),
    # targets
    (r"alerts?|incidents?|cases?|warnings?|suspicious|mismatch(?:es)?|problems?|issues?|theft|chori|events?",
     "target", "alerts"),
    (r"bills?|receipts?|invoices?", "target", "bills"),
    (r"carts?|picked|pick|took|taken|uthaya|uthaye|liya|liye|bought|kharida", "target", "cart"),
    (r"customers?|people|persons?|grahak|log", "target", "customers"),
    (r"items?|products?|things?|saman|samaan|maal", "target", "items"),
    # severity
    (r"high|serious|urgent|critical|important|bada|badi", "severity", "high"),
    (r"medium", "severity", "medium"),
    (r"\blow\b|minor", "severity", "low"),
    # staff status
    (r"pending|open|undecided|waiting|unchecked|not checked|not decided|new|to check|baaki", "status", "pending"),
    (r"approved|confirmed|true alarms?|sahi", "status", "approved"),
    (r"dismissed|false alarms?|rejected|wrong alerts?|galat", "status", "dismissed"),
    (r"decided|closed|resolved|handled", "status", "decided"),
]
FILLER = set("show me list all the a an what which who were was is are did do does any there tell give find get "
             "of in on at for from to and or with by please my our shop store today kya hai hain hua hue gaya gaye "
             "kuch koi dikhao batao bataiye mujhe ke ki ka se me mein par ne have has had been be most yet still so far wale wali who that".split())
BILL_NO = re.compile(r"\b(?:bill|receipt|invoice)\s*(?:no\.?|number|#)?\s*([a-z]{0,4}-?\d{1,6})\b|\b([a-z]{1,4}-\d{1,6})\b")
CUSTOMER = re.compile(r"\b(?:customer|cust|grahak|person|id)\s*(?:no\.?|number|#)?\s*(\d{1,5})\b")
KIND_WORDS = {"unbilled": "may not have been billed", "hidden": "went into a bag or pocket",
              "no_bill": "had no bill", "weak": "were suggested by hand movement only",
              "hidden_paid": "went into a bag but were billed"}
WHY = {"unscanned": "not scanned", "concealed_unpaid": "hidden, not billed", "unconfirmed": "hand movement only",
       "concealed_paid": "hidden but billed", "no_bill": "no bill linked"}


@dataclass
class Query:
    text: str
    target: str = "alerts"               # items / alerts / bills / cart / customers
    op: str = "list"                     # list / count / by_hour / by_product
    kinds: set = field(default_factory=set)
    severity: str = None
    status: str = None                   # pending / approved / dismissed / decided / None (= all but dismissed)
    customer: int = None
    bill_no: str = None
    product: str = None
    window: object = None
    corrections: dict = field(default_factory=dict)

    def reading(self):
        bits = [{"items": "items", "alerts": "alerts", "bills": "bills", "cart": "cart items",
                 "customers": "customers"}[self.target]]
        if self.kinds:
            bits.append("that " + " / ".join(KIND_WORDS[k] for k in sorted(self.kinds)))
        if self.product:
            bits.append(f"matching '{self.product}'")
        if self.customer is not None:
            bits.append(f"of customer {self.customer}")
        if self.bill_no:
            bits.append(f"bill {self.bill_no.upper()}")
        if self.severity:
            bits.append(f"severity {self.severity}")
        if self.status:
            bits.append(f"status {self.status}")
        bits.append(self.window.label if self.window else "all dates")
        op = {"list": "list", "count": "count", "by_hour": "count per hour", "by_product": "count per product"}[self.op]
        s = f"{op} {' '.join(bits)}"
        if self.corrections:
            s += " (spelling: " + ", ".join(f"{a}->{b}" for a, b in self.corrections.items()) + ")"
        return s


@dataclass
class Answer:
    text: str
    columns: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    query: Query = None

    @property
    def understood(self):
        return self.query.reading() if self.query else ""

    def table_lines(self, limit=20):
        if not self.rows or not self.columns:
            return []
        rows = [[str(r.get(c, "")) for c in self.columns] for r in self.rows[:limit]]
        w = [min(60, max(len(c), *(len(r[i]) for r in rows))) for i, c in enumerate(self.columns)]
        out = ["  ".join(c.ljust(w[i]) for i, c in enumerate(self.columns))]
        out += ["  ".join(v[:60].ljust(w[i]) for i, v in enumerate(r)) for r in rows]
        if len(self.rows) > limit:
            out.append(f"... {len(self.rows) - limit} more")
        return out

    def to_dict(self):
        return {"text": self.text, "understood": self.understood, "columns": self.columns,
                "rows": [{k: (v.isoformat(sep=" ") if isinstance(v, datetime) else v) for k, v in r.items()}
                         for r in self.rows]}


# ---------------------------------------------------------------- parsing
def _vocab():
    words, known = set(), set()
    for pat, _, _ in PHRASES:
        for alt in pat.replace("\\b", "").split("|"):
            if re.fullmatch(r"[a-z]+", alt) and len(alt) >= 5:
                words.add(alt)
            known.update(re.findall(r"[a-z]{3,}", alt))
    return sorted(words), known


_VOCAB, _KNOWN = _vocab()


def _correct(text):
    """Fix spelling of keywords only (unscaned -> unscanned). Product names are left to the NER."""
    fixes, out = {}, []
    lex = load_lexicon()
    for w in re.findall(r"[a-z0-9:.\-/#]+|[ऀ-ॿ]+", text):
        if process and len(w) >= 5 and w.isalpha() and w not in _KNOWN and w not in lex.vocab and w not in FILLER:
            best = process.extractOne(w, _VOCAB, scorer=fuzz.ratio, score_cutoff=82)
            if best:
                fixes[w] = best[0]
                w = best[0]
        out.append(w)
    return " ".join(out), fixes


def parse_question(text, now=None):
    raw = text.strip().lower()
    q = Query(text=text)
    s, q.corrections = _correct(raw.replace("?", " ").replace(",", " ").replace("'", ""))
    q.window, s = when(s, now)
    m = BILL_NO.search(s)
    if m:
        q.bill_no = (m.group(1) or m.group(2)).upper()
        s = s[:m.start()] + " bill " + s[m.end():]
    m = CUSTOMER.search(s)
    if m:
        q.customer = int(m.group(1))
        s = s[:m.start()] + " " + s[m.end():]
    slots = {"target": [], "op": [], "severity": [], "status": []}
    for pat, slot, val in PHRASES:
        rx = re.compile(rf"\b(?:{pat})\b")
        if rx.search(s):
            if slot == "kind":
                q.kinds.add(val)
            else:
                slots[slot].append(val)
            s = rx.sub(" ", s)
    if "hidden_paid" in q.kinds:
        q.kinds -= {"hidden", "unbilled"}
    if slots["op"]:
        q.op = "by_hour" if "by_hour" in slots["op"] else "by_product" if "by_product" in slots["op"] else "count"
    q.severity = slots["severity"][0] if slots["severity"] else None
    q.status = slots["status"][0] if slots["status"] else None
    t = slots["target"]
    if q.bill_no and not q.kinds:
        q.target = "bills"
    elif "customers" in t and q.customer is None:
        q.target = "customers"
    elif "alerts" in t:
        q.target = "alerts"
    elif "bills" in t and not q.kinds:
        q.target = "bills"
    elif q.kinds:
        q.target = "items"
    elif "cart" in t or (q.customer is not None and not t) or ("items" in t):
        q.target = "cart"
    elif q.op == "by_product":
        q.target = "items"
    # leftover words: a product?
    rest = [w for w in re.findall(r"[a-z0-9]+|[ऀ-ॿ]+", s) if w not in FILLER and not w.isdigit()]
    if rest:
        p = parse(" ".join(rest), load_lexicon())
        if p.brand or p.categories:
            q.product = " ".join(rest)
    return q


# ---------------------------------------------------------------- data
def _d(v):
    return v if isinstance(v, dict) else json.loads(v or "{}")


def _checks(eng, q, pad_h=2):
    """checks rows (+ video start/name) near the window; precise filtering happens later per row/item."""
    sel = sa.select(checks, videos.c.started_at.label("v_start"), videos.c.name.label("v_name"),
                    videos.c.camera.label("v_camera")).select_from(
        checks.outerjoin(videos, checks.c.video_id == videos.c.id)).order_by(checks.c.event_at)
    w = q.window
    if w and w.start is not None:
        sel = sel.where(checks.c.event_at >= w.start - timedelta(hours=pad_h))
    if w and w.end is not None:
        sel = sel.where(checks.c.event_at < w.end + timedelta(hours=pad_h))
    if q.customer is not None:
        sel = sel.where(checks.c.customer == q.customer)
    with eng.connect() as c:
        rows = [dict(r._mapping) for r in c.execute(sel)]
    for r in rows:
        r["details"] = _d(r["details"])
    return rows


def _status_ok(q, status):
    """-> True (keep), False (other status asked), None (dismissed, left out by default)"""
    if q.status is None and status == "dismissed":
        return None
    if q.status == "decided":
        return status in ("approved", "dismissed")
    if q.status:
        return status == q.status
    return True


def _item_time(r, it):
    start = r.get("v_start")
    if start is None and r["details"].get("start"):
        start = datetime.fromisoformat(r["details"]["start"])
    t = it.get("t_pick") if it.get("t_pick") is not None else it.get("t_conceal")
    return start + timedelta(seconds=float(t)) if start is not None and t is not None else r["event_at"]


def _product_hit(m, product, label, bill_names=()):
    if not product:
        return True
    if label and m.score(product, label) >= 0.6 and not parse(label).generic:
        return True
    return any(m.score(product, b) >= 0.6 for b in bill_names)


def _bill_names(r):
    return [l["name"] for b in r["details"].get("bills", []) for l in b.get("lines", [])]


# ---------------------------------------------------------------- answering
def _items(eng, q, m):
    want = set()
    k = q.kinds or {"unbilled"}
    if "hidden_paid" in k:
        want |= {"concealed_paid"}
    if "hidden" in k and "unbilled" in k:
        want |= {"concealed_unpaid"}
    elif "hidden" in k:
        want |= {"concealed_unpaid", "concealed_paid"}
    elif "unbilled" in k:
        want |= {"unscanned", "concealed_unpaid", "unconfirmed", "no_bill"}
    if "no_bill" in k:
        want |= {"no_bill"}
    if "weak" in k:
        want |= {"unconfirmed"}
    out, skipped = [], 0
    for r in _checks(eng, q):
        d = r["details"]
        if q.severity and r["severity"] != q.severity:
            continue
        items = {i["item_no"]: i for i in d.get("items", [])}
        hits = []
        for key in ("unscanned", "concealed_unpaid", "unconfirmed", "concealed_paid"):
            if key in want and r["kind"] != "no_bill":      # with no bill, every item is "unscanned": say why once
                hits += [(n, key) for n in d.get(key, [])]
        if "no_bill" in want and r["kind"] == "no_bill":
            hits += [(i["item_no"], "no_bill") for i in d.get("items", []) if i.get("status") in ("in_cart", "concealed")]
        for n, key in hits:
            it = items.get(n, {})
            t = _item_time(r, it)
            if t not in q.window or not _product_hit(m, q.product, it.get("label"), _bill_names(r) if q.product else ()):
                continue
            ok = _status_ok(q, r["status"])
            if not ok:
                skipped += ok is None
                continue
            out.append({"time": t, "at": f"{t:%d %b} {clock(t)}", "customer": r["customer"],
                        "item": item_name(it.get("label")) or "item (camera cannot name it)", "why": WHY[key],
                        "check": r["id"], "severity": r["severity"], "status": r["status"],
                        "video": r.get("v_name") or ""})
    return out, skipped


def _alerts(eng, q, m):
    out, skipped = [], 0
    for r in _checks(eng, q):
        if r["kind"] == "ok" and not q.kinds & {"hidden_paid"}:
            continue
        if r["event_at"] not in q.window:
            continue
        if q.severity and r["severity"] != q.severity:
            continue
        d = r["details"]
        if q.kinds:
            has = {"unbilled": r["kind"] == "no_bill" or bool(d.get("unscanned") or d.get("concealed_unpaid")
                                                                  or d.get("unconfirmed")),
                   "hidden": bool(d.get("concealed_unpaid") or d.get("concealed_paid")),
                   "no_bill": r["kind"] == "no_bill", "weak": bool(d.get("unconfirmed")),
                   "hidden_paid": bool(d.get("concealed_paid"))}
            if not all(has[k] for k in q.kinds):
                continue
        if q.product and not any(_product_hit(m, q.product, i.get("label")) for i in d.get("items", [])) \
                and not _product_hit(m, q.product, None, _bill_names(r)):
            continue
        ok = _status_ok(q, r["status"])
        if not ok:
            skipped += ok is None
            continue
        out.append({"time": r["event_at"], "at": f"{r['event_at']:%d %b} {clock(r['event_at'])}",
                    "check": r["id"], "customer": r["customer"], "severity": r["severity"], "status": r["status"],
                    "alert": r["alert_text"] if r["alert_text"] else write_alert(r), "video": r.get("v_name") or ""})
    return out, skipped


def _cart(eng, q, m):
    sel = sa.select(cart_items, videos.c.name.label("v_name"), videos.c.started_at.label("v_start")).select_from(
        cart_items.join(videos, cart_items.c.video_id == videos.c.id)).order_by(videos.c.started_at, cart_items.c.item_no)
    if q.customer is not None:
        sel = sel.where(cart_items.c.customer == q.customer)
    with eng.connect() as c:
        rows = [dict(r._mapping) for r in c.execute(sel)]
    out = []
    for r in rows:
        t = r["picked_at"] or r["v_start"]
        if t not in q.window or not _product_hit(m, q.product, r["camera_label"]):
            continue
        out.append({"time": t, "at": f"{t:%d %b} {clock(t)}", "customer": r["customer"], "item_no": r["item_no"],
                    "item": item_name(r["camera_label"]) or "item (camera cannot name it)",
                    "status": {"in_cart": "in cart", "put_back": "put back", "concealed": "bag or pocket"}[r["status"]],
                    "evidence": r["evidence"], "video": r["v_name"], "video_id": r["video_id"]})
    if q.customer is not None and out and q.window.start is None:
        last = max(o["video_id"] for o in out)          # customer numbers restart per video: use the latest
        out = [o for o in out if o["video_id"] == last]
    return out


def _bills(eng, q, m):
    sel = sa.select(bills, videos.c.name.label("v_name")).select_from(
        bills.outerjoin(videos, bills.c.video_id == videos.c.id)).order_by(bills.c.billed_at)
    if q.bill_no:
        sel = sel.where(sa.func.upper(bills.c.bill_no) == q.bill_no.upper())
    if q.customer is not None:
        sel = sel.where(bills.c.customer == q.customer)
    with eng.connect() as c:
        rows = [dict(r._mapping) for r in c.execute(sel)]
        lines = {}
        if rows:
            for l in c.execute(sa.select(bill_lines).where(bill_lines.c.bill_id.in_([r["id"] for r in rows]))):
                lines.setdefault(l.bill_id, []).append(dict(l._mapping))
    out = []
    for r in rows:
        if r["billed_at"] not in q.window:
            continue
        ls = lines.get(r["id"], [])
        if q.product and not any(m.score(q.product, l["name"]) >= 0.6 for l in ls):
            continue
        out.append({"time": r["billed_at"], "at": f"{r['billed_at']:%d %b} {clock(r['billed_at'])}",
                    "bill": r["bill_no"], "customer": r["customer"] if r["customer"] is not None else "-",
                    "link": r["link"], "items": join([canonical(l["name"]) + (f" x{l['qty']}" if l["qty"] > 1 else "")
                                                      for l in ls]),
                    "units": sum(l["qty"] for l in ls), "video": r["v_name"] or ""})
    return out


def _when_words(label):
    if label == "all dates":
        return "(all dates)"
    if label.startswith("the last"):
        return "in " + label
    if label[0].isdigit():
        return "on " + label
    return label


def answer(eng, q, matcher=None):
    m = matcher or FuzzyMatcher()
    win = _when_words(q.window.label)
    skipped = 0
    if q.target == "bills":
        rows = _bills(eng, q, m)
        cols = ["bill", "at", "customer", "items", "link"]
        if q.bill_no and rows:
            b = rows[0]
            who = f"linked to customer {b['customer']} ({b['link']})" if b["customer"] != "-" else "not linked to anyone"
            text = f"Bill {b['bill']} at {b['at']}, {who}: {b['items'] or 'no lines'}."
        elif q.bill_no:
            text = f"No bill {q.bill_no} found."
        else:
            text = f"{len(rows)} bill{'s' if len(rows) != 1 else ''} {win}" + (f" with '{q.product}'" if q.product else "") + "."
    elif q.target == "cart":
        rows = _cart(eng, q, m)
        cols = ["at", "customer", "item_no", "item", "status", "evidence", "video"]
        if q.customer is not None and rows:
            live = [r for r in rows if r["status"] != "put back"]
            text = (f"Customer {q.customer} ({rows[0]['video']}) picked {len(live)} item{'s' if len(live) != 1 else ''}"
                    f": {join([r['item'].split(' (')[0] + ' at ' + r['at'].split(' ', 2)[-1] + ('' if r['status'] == 'in cart' else ', ' + r['status']) for r in live])}.")
            pb = len(rows) - len(live)
            if pb:
                text += f" {pb} more {'was' if pb == 1 else 'were'} put back."
            text += " (Customer numbers are temporary and restart for every video.)"
        elif q.customer is not None:
            text = f"No cart found for customer {q.customer} {win}."
        else:
            text = f"{len(rows)} item{'s' if len(rows) != 1 else ''} picked {win}" + (f" matching '{q.product}'" if q.product else "") + "."
    elif q.target == "customers":
        rows, skipped = _alerts(eng, q, m)
        custs = sorted({(r["video"], r["customer"]) for r in rows})
        text = f"{len(custs)} customer{'s' if len(custs) != 1 else ''} had an alert {win}."
        cols = ["at", "customer", "severity", "status", "video"]
    elif q.target == "items":
        rows, skipped = _items(eng, q, m)
        cols = ["at", "customer", "item", "why", "check", "status"]
        what = " / ".join(KIND_WORDS[k] for k in sorted(q.kinds or {"unbilled"}))
        prod = f" matching '{q.product}'" if q.product else ""
        if rows:
            by = Counter(r["why"] for r in rows)
            text = (f"{len(rows)} item{'s' if len(rows) != 1 else ''}{prod} {what} {win}: "
                    + ", ".join(f"{n} {w}" for w, n in by.most_common()) + ".")
            pend = len({r["check"] for r in rows if r["status"] == "pending"})
            if pend:
                text += f" {pend} alert{'s are' if pend != 1 else ' is'} still waiting for a staff decision."
        else:
            text = f"No items{prod} {what} {win}."
    else:
        rows, skipped = _alerts(eng, q, m)
        cols = ["check", "at", "customer", "severity", "status", "alert"]
        if rows:
            sev = Counter(r["severity"] for r in rows)
            st = Counter(r["status"] for r in rows)
            text = (f"{len(rows)} alert{'s' if len(rows) != 1 else ''} {win}: "
                    + ", ".join(f"{sev[s]} {s}" for s in ("high", "medium", "low") if sev[s]) + ". "
                    + ", ".join(f"{n} {s}" for s, n in st.most_common()) + ".")
        else:
            text = f"No alerts {win}" + (f" matching '{q.product}'" if q.product else "") + "."
    if q.op in ("by_hour", "by_product") and rows:
        if q.op == "by_hour":
            cnt = Counter(r["time"].hour for r in rows)
            rows = [{"hour": f"{clock(datetime(2000, 1, 1, h))} - {clock(datetime(2000, 1, 1, (h + 1) % 24))}",
                     "count": n} for h, n in sorted(cnt.items(), key=lambda x: (-x[1], x[0]))]
            text = f"Most were between {rows[0]['hour'].replace(' - ', ' and ')} ({rows[0]['count']}), {win}."
            cols = ["hour", "count"]
        else:
            cnt = Counter(r.get("item", "?") for r in rows)
            rows = [{"item": k, "count": n} for k, n in cnt.most_common()]
            top = [r["item"] for r in rows if r["count"] == rows[0]["count"]]
            text = (f"Most often: {join(top)} ({rows[0]['count']} each), {win}." if len(top) > 1 else
                    f"Most often: {top[0]} ({rows[0]['count']}), {win}.")
            cols = ["item", "count"]
    if skipped:
        text += (f" ({skipped} dismissed by staff as {'a false alarm' if skipped == 1 else 'false alarms'}, "
                 f"not counted.)")
    return Answer(text=text, columns=cols, rows=rows, query=q)


def ask(eng, text, now=None, matcher=None):
    """One question in, Answer out (text, columns, rows, understood)."""
    return answer(eng, parse_question(text, now), matcher)
