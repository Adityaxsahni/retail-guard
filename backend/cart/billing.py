"""Bills from the counter, and which temporary customer id each bill belongs to.

Bill file (CSV, one row per bill line; export it from the billing software or
type it in for the demo):

    bill_no,time,item,qty,price,customer
    B-101,2026-12-15 17:42:10,Parle-G Biscuit 100g,2,10,
    B-101,2026-12-15 17:42:10,Amul Taaza Milk 500ml,1,27,
    B-102,2026-12-15 17:44:55,Bisleri Water 1L,1,20,7

`customer` is optional: leave it empty and the bill is linked automatically
to the person who stood at the counter just before `time` (needs people.csv
from cv.action.live). Fill it in by hand to override the automatic link.
"""
import csv
from dataclasses import dataclass, field
from datetime import datetime, timedelta


@dataclass
class BillLine:
    name: str
    qty: int = 1
    price: float = None


@dataclass
class Bill:
    bill_no: str
    time: datetime
    lines: list = field(default_factory=list)
    customer: int = None          # linked temporary id, or None
    link: str = "none"            # manual / counter_zone / in_view / none
    link_note: str = ""

    @property
    def units(self):
        return sum(l.qty for l in self.lines)


def parse_time(s, day=None):
    s = s.strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M", "%d-%m-%Y %H:%M:%S", "%d/%m/%Y %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    for fmt in ("%H:%M:%S", "%H:%M"):             # time only: same day as the video
        try:
            t = datetime.strptime(s, fmt)
            d = day or datetime.now()
            return d.replace(hour=t.hour, minute=t.minute, second=t.second, microsecond=0)
        except ValueError:
            pass
    raise ValueError(f"cannot read time {s!r} (use YYYY-MM-DD HH:MM:SS)")


def load_bills(path, day=None):
    bills = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            no = r["bill_no"].strip()
            b = bills.get(no)
            if b is None:
                b = bills[no] = Bill(no, parse_time(r["time"], day))
                cust = (r.get("customer") or "").strip()
                if cust:
                    b.customer, b.link, b.link_note = int(float(cust)), "manual", "typed in the bill file"
            name = (r.get("item") or "").strip()
            if name:
                b.lines.append(BillLine(name, int(float(r.get("qty") or 1)),
                                        float(r["price"]) if (r.get("price") or "").strip() else None))
    return sorted(bills.values(), key=lambda b: b.time)


def _inside(box, zone, w, h):
    if zone is None:
        return True
    cx, cy = (box[0] + box[2]) / 2 / w, (box[1] + box[3]) / 2 / h
    return zone[0] <= cx <= zone[2] and zone[1] <= cy <= zone[3]


def staff_ids(people, cfg, w, h):
    """People who spend most of their time in the staff zone (behind the counter)."""
    if cfg.staff_zone is None:
        return set()
    out = set()
    for cid, rows in people.items():
        n_in = sum(_inside(r[1:], cfg.staff_zone, w, h) for r in rows)
        if rows and n_in / len(rows) >= cfg.staff_frac:
            out.add(cid)
    return out


def link_bills(bills, people, start, cfg, w, h, skip=(), carts=None):
    """Give each bill without a manual link the customer who stood at the
    counter (or, without a counter zone, was in view) longest in the
    `link_window_s` before the bill time. Ties go to a customer with items."""
    carts = carts or {}
    taken = {}
    for b in bills:
        if b.link == "manual":
            continue
        if not people:
            b.link_note = "no people.csv: add a customer column to the bill file"
            continue
        t_bill = (b.time - start).total_seconds()
        lo, hi = t_bill - cfg.link_window_s, t_bill + cfg.link_after_s
        score = {}
        for cid, rows in people.items():
            if cid in skip:
                continue
            n = sum(1 for r in rows if lo <= r[0] <= hi and _inside(r[1:], cfg.counter_zone, w, h))
            if n:
                score[cid] = n
        if not score:
            b.link_note = "nobody at the counter in the camera view at that time"
            continue
        ranked = sorted(score, key=lambda c: (score[c], c in carts, -taken.get(c, 0)), reverse=True)
        b.customer = ranked[0]
        b.link = "counter_zone" if cfg.counter_zone is not None else "in_view"
        b.link_note = (f"{len(score)} people near the counter; picked the one there longest"
                       if len(score) > 1 else "only person near the counter")
        taken[b.customer] = taken.get(b.customer, 0) + 1
    return bills


def in_video(bills, start, duration_s, margin_s=60):
    """Only bills printed while this video was recording (plus a minute either side)."""
    end = start + timedelta(seconds=duration_s)
    return [b for b in bills if start - timedelta(seconds=margin_s) <= b.time <= end + timedelta(seconds=margin_s)]
