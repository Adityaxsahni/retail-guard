"""Step 6: build the virtual carts of one processed video, store them, compare
them with the bills, and raise silent alerts for staff.

    # 1. Step 5 (or Step 4) on the video first:
    python -m cv.action.live --video data/own_clips/shop_cam1_20261215.mp4
    # 2. then Step 6 with the bills printed while it was recording:
    python -m backend.cart.run results/action_live/shop_cam1_20261215 \
        --bills data/bills/2026-12-15.csv --start "2026-12-15 17:40:00" \
        --counter-zone 0.65,0.3,1,1 --staff-zone 0.8,0,1,0.3

    python -m backend.cart.demo      # everything with made-up events, no video needed

Database: $DRISHTICART_DB or --db (PostgreSQL URL), else a SQLite file in
data/processed/. Writes to --out (default results/cart/<video name>/):
  report.md    every customer: cart, bill, result, alert text
  checks.json  the same, for Step 7 and Step 8
  clips/       evidence clip per alert, cut from overlay.mp4 (heads blurred)
"""
import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path

from .alerts import alert_text, clip_window, cut_clip, wall, clock
from .billing import in_video, link_bills, load_bills, parse_time, staff_ids
from .cart import CONCEALED, build_carts, cart_summary
from .config import CartConfig, db_url
from .db import connect, save_video, set_clip
from .events import load_events, load_meta, load_people
from .match import SimpleMatcher, compare


def make_checks(carts, bill_list, start, cfg, matcher=None, duration_s=None, writer=None):
    """One result per customer who has items in the cart or a bill. Returns list of dicts.
    writer: optional Step 7 function row -> alert text (nlp.alerts.writer('en' | 'hi' | 'hinglish'))"""
    by_cust = {}
    for b in bill_list:
        if b.customer is not None:
            by_cust.setdefault(b.customer, []).append(b)
    out = []
    for cust in sorted(set(carts) | set(by_cust)):
        items = carts.get(cust, [])
        live = [i for i in items if i.in_cart]
        blist = by_cust.get(cust, [])
        lines = [l for b in blist for l in b.lines]
        res = compare(items, lines, cfg, matcher)
        if not blist:
            if not live or not cfg.flag_no_bill:
                continue                       # only browsed, or put everything back
            kind = "no_bill"
            sev = "medium" if any(i.status == CONCEALED for i in live) else "low"
            when = wall(start, max(i.t_last for i in live))
            bill_time = None
        else:
            kind = "mismatch" if res.missing else "ok"
            sev = res.severity
            bill_time = max(b.time for b in blist)
            when = bill_time
        bill_nos = [b.bill_no for b in blist]
        text = alert_text(kind, cust, res, when, bill_nos, len(live))
        # evidence clip: the flagged items' pick / hide moments (whole cart if nothing is flagged);
        # the counter moment is a second, short clip
        # (an unscanned item: camera labels rarely say WHICH item, so every visible item's pick is in the clip)
        if kind == "mismatch":
            visible = [i for i in live if i.status != CONCEALED and i.evidence != ["pose"]] if res.unscanned else []
            flagged = res.concealed_unpaid + res.unconfirmed + visible
        else:
            flagged = live or items
        t_from, t_to = clip_window(flagged, cfg.clip_pad_s, duration_s) if flagged else (None, None)
        t_bill = (bill_time - start).total_seconds() if bill_time else None
        counter = [round(max(0.0, t_bill - cfg.counter_clip_s), 2), round(t_bill + cfg.clip_pad_s, 2)] \
            if t_bill is not None and kind != "ok" else None
        details = {
            "items": [dict(i.to_dict(), at=clock(wall(start, i.t_first))) for i in items],
            "bills": [{"bill_no": b.bill_no, "time": b.time.isoformat(sep=" "), "link": b.link,
                       "link_note": b.link_note, "lines": [l.__dict__ for l in b.lines]} for b in blist],
            "pairs": res.pairs,
            "unscanned": [i.item_no for i in res.unscanned],
            "concealed_unpaid": [i.item_no for i in res.concealed_unpaid],
            "unconfirmed": [i.item_no for i in res.unconfirmed],
            "concealed_paid": [i.item_no for i in res.concealed_paid],
            "extra_billed": res.extra_billed,
            "cart": cart_summary(items),
            "match_mode": cfg.match_mode,
            "counter_clip_s": counter,
            "start": start.isoformat(sep=" "),
        }
        row = dict(customer=cust, bill_nos=",".join(bill_nos), kind=kind, severity=sev,
                   picked=res.picked, scanned=res.scanned, n_unscanned=len(res.unscanned),
                   n_concealed_unpaid=len(res.concealed_unpaid), n_unconfirmed=len(res.unconfirmed),
                   alert_text=text, details=details, event_at=when, t_from=t_from, t_to=t_to,
                   status="no_issue" if kind == "ok" else "pending")
        if writer:
            row["alert_text"] = writer(row)
        out.append({"row": row, "items": items})
    return out


def _zone(s):
    if not s:
        return None
    v = tuple(float(x) for x in s.split(","))
    if len(v) != 4 or not all(0 <= x <= 1 for x in v) or v[0] >= v[2] or v[1] >= v[3]:
        raise SystemExit(f"zone must be x1,y1,x2,y2 as fractions 0-1, got {s}")
    return v


def write_report(out, name, start, cfg, carts, bill_list, checks, staff, db):
    out.mkdir(parents=True, exist_ok=True)
    js = [{"id": c.get("id"), **{k: (v.isoformat(sep=" ") if isinstance(v, datetime) else v)
                                 for k, v in c["row"].items()}} for c in checks]
    (out / "checks.json").write_text(json.dumps(js, indent=2, default=str))
    sev_order = {"high": 0, "medium": 1, "low": 2, "none": 3}
    L = [f"# Step 6 cart check: {name}", "",
         f"Video start {start:%Y-%m-%d %H:%M:%S}, match mode `{cfg.match_mode}`, database `{db}`.", "",
         "Every alert is silent and waits for a staff decision. Nothing is done automatically.", "",
         "| Check | Customer | Bill | Picked | Scanned | Result | Severity | Clip (s) |",
         "|---|---|---|---|---|---|---|---|"]
    for c in sorted(checks, key=lambda c: (sev_order[c["row"]["severity"]], c["row"]["customer"])):
        r = c["row"]
        clip = f"{r['t_from']:.0f}-{r['t_to']:.0f}" if r["t_from"] is not None else ""
        L.append(f"| {c.get('id', '')} | {r['customer']} | {r['bill_nos'] or '-'} | {r['picked']} | {r['scanned']} "
                 f"| {r['kind']} | {r['severity']} | {clip} |")
    L += ["", "## Alert text", ""]
    for c in checks:
        if c["row"]["kind"] != "ok":
            L.append(f"* [{c['row']['severity']}] {c['row']['alert_text']}")
    if not any(c["row"]["kind"] != "ok" for c in checks):
        L.append("No alerts.")
    L += ["", "## Virtual carts", "", "| Customer | Item | Camera label | Status | Evidence | Picked at (s) | Note |",
          "|---|---|---|---|---|---|---|"]
    for cust, items in sorted(carts.items()):
        for i in items:
            note = []
            if i.t_putback is not None:
                note.append(f"put back {i.t_putback:.1f}s")
            if i.t_conceal is not None:
                note.append(f"hidden {i.t_conceal:.1f}s")
            tp = f"{i.t_pick:.1f}" if i.t_pick is not None else "-"
            L.append(f"| {cust} | {i.item_no} | {i.label} | {i.status} | {'+'.join(i.evidence)} | {tp} | {', '.join(note)} |")
    L += ["", "## Bills", "", "| Bill | Time | Units | Customer | Link | Note |", "|---|---|---|---|---|---|"]
    for b in bill_list:
        L.append(f"| {b.bill_no} | {b.time:%H:%M:%S} | {b.units} | {b.customer if b.customer is not None else '-'} "
                 f"| {b.link} | {b.link_note} |")
    if staff:
        L += ["", f"Ignored as staff (most of their time in the staff zone): {sorted(staff)}"]
    (out / "report.md").write_text("\n".join(L) + "\n")


def run(folder, bills_csv=None, start=None, cfg=None, db=None, out=None, camera="", name=None,
        clips=True, matcher=None, quiet=False, writer=None):
    cfg = cfg or CartConfig()
    folder = Path(folder)
    events, people, meta = load_events(folder), load_people(folder), load_meta(folder)
    fps = meta.get("fps") or 25.0
    duration = (meta["frames"] / fps) if meta.get("frames") else \
        max([e["t"] for e in events] + [r[0] for rows in people.values() for r in rows] + [0.0])
    name = name or Path(str(meta.get("video") or folder.name)).stem
    if start is None:
        v = Path(str(meta.get("video", "")))
        if v.is_file():
            start = datetime.fromtimestamp(v.stat().st_mtime) - timedelta(seconds=duration)
            msg = "from the video file's modified time"
        else:
            start = datetime.now() - timedelta(seconds=duration)
            msg = "unknown, using now minus the video length"
        start = start.replace(microsecond=0)
        if not quiet:
            print(f"  ! --start not given: video start {start:%Y-%m-%d %H:%M:%S} ({msg}). "
                  f"Give --start so bills line up.")
    w, h = meta.get("width") or 0, meta.get("height") or 0
    if (cfg.counter_zone or cfg.staff_zone) and not (w and h):
        raise SystemExit("zones need the frame size: meta.json is missing (run cv.action.live from Step 6 on)")
    staff = staff_ids(people, cfg, w, h)
    carts = build_carts(events, cfg, skip=staff)
    bill_list = []
    if bills_csv:
        all_bills = load_bills(bills_csv, day=start)
        bill_list = in_video(all_bills, start, duration)
        link_bills(bill_list, people, start, cfg, w or 1, h or 1, skip=staff, carts=carts)
    checks = make_checks(carts, bill_list, start, cfg, matcher or SimpleMatcher(), duration, writer)
    eng = connect(db)
    vid = save_video(eng, name, camera, start, duration, folder, carts, bill_list, checks)
    out = Path(out or f"results/cart/{name}")
    overlay = folder / "overlay.mp4"
    if clips and overlay.exists():
        for c in checks:
            r = c["row"]
            if r["kind"] != "ok" and r["t_from"] is not None and not c.get("kept_decision"):
                p = cut_clip(overlay, r["t_from"], r["t_to"], out / "clips" / f"check_{c['id']}.mp4")
                if p:
                    r["clip_path"] = str(p)
                    set_clip(eng, c["id"], p)
                cc = r["details"].get("counter_clip_s")
                if cc:
                    cut_clip(overlay, cc[0], cc[1], out / "clips" / f"check_{c['id']}_counter.mp4")
    write_report(out, name, start, cfg, carts, bill_list, checks, staff, eng.url.render_as_string(hide_password=True))
    if not quiet:
        n_items = sum(len([i for i in v if i.in_cart]) for v in carts.values())
        print(f"video {name}: {len(carts)} customers with carts ({n_items} items), {len(bill_list)} bills, "
              f"{sum(b.customer is not None for b in bill_list)} linked")
        for c in checks:
            r = c["row"]
            tag = "ok    " if r["kind"] == "ok" else f"{r['severity'].upper():6s}"
            kept = "  (staff already decided on this one; kept)" if c.get("kept_decision") else ""
            print(f"  [{tag}] #{c['id']}: {r['alert_text']}{kept}")
        print(f"stored in {eng.url.render_as_string(hide_password=True)} (video id {vid}); wrote {out}")
    return {"video_id": vid, "carts": carts, "bills": bill_list, "checks": checks, "engine": eng, "out": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="output folder of cv.action.live (or cv.deep.track) for one video")
    ap.add_argument("--bills", help="bills CSV (bill_no,time,item,qty,price[,customer])")
    ap.add_argument("--start", help='wall-clock time of the first video frame, "YYYY-MM-DD HH:MM:SS"')
    ap.add_argument("--camera", default="", help="camera name, e.g. cam1_top")
    ap.add_argument("--counter-zone", help="x1,y1,x2,y2 (fractions of the frame): customer side of the counter")
    ap.add_argument("--staff-zone", help="x1,y1,x2,y2: behind the counter; people mostly here are staff")
    ap.add_argument("--match-mode", choices=["count", "name"], default=None)
    ap.add_argument("--matcher", choices=["simple", "fuzzy"], default="simple",
                    help="product-name matcher: simple (Step 6 word list) or fuzzy (Step 7 NER + fuzzy, nlp/)")
    ap.add_argument("--alert-lang", choices=["en", "hi", "hinglish"], default=None,
                    help="write alert text with Step 7 (nlp/alerts.py) in this language")
    ap.add_argument("--db", default=None, help=f"database URL (default {db_url()})")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-clips", action="store_true")
    a = ap.parse_args()
    cfg = CartConfig(counter_zone=_zone(a.counter_zone), staff_zone=_zone(a.staff_zone))
    if a.match_mode:
        cfg.match_mode = a.match_mode
    matcher = writer = None
    if a.matcher == "fuzzy":
        from nlp.matcher import FuzzyMatcher
        matcher = FuzzyMatcher()
    if a.alert_lang:
        from nlp.alerts import writer as nlp_writer
        writer = nlp_writer(a.alert_lang)
    run(a.folder, a.bills, parse_time(a.start) if a.start else None, cfg, a.db, a.out, a.camera,
        clips=not a.no_clips, matcher=matcher, writer=writer)


if __name__ == "__main__":
    main()
