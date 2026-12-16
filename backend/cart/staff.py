"""Staff side of Step 6, from the command line (Step 8 puts this in the dashboard).

    python -m backend.cart.staff list                 # pending alerts, newest first
    python -m backend.cart.staff list --all
    python -m backend.cart.staff show 12              # cart, bill and clip of alert 12
    python -m backend.cart.staff approve 12 --by "Ramesh (counter)" --note "item found in bag, paid"
    python -m backend.cart.staff dismiss 13 --by owner --note "paid at second counter"
    python -m backend.cart.staff purge --days 30      # delete old carts, bills and closed alerts

Approve = staff checked the clip and agree something was missed (the item is
then billed politely, as the shop decides). Dismiss = false alarm. The program
never decides, blocks or contacts anyone by itself.
"""
import argparse
import json

from .config import CartConfig, db_url
from .db import connect, customer_cart, decide, list_checks, purge


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=None, help=f"database URL (default {db_url()})")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("list")
    p.add_argument("--all", action="store_true", help="also decided and no-issue checks")
    p.add_argument("--min-severity", choices=["low", "medium", "high"], default=None)
    p = sub.add_parser("show")
    p.add_argument("id", type=int)
    for d in ("approve", "dismiss"):
        p = sub.add_parser(d)
        p.add_argument("id", type=int)
        p.add_argument("--by", required=True, help="who decided (name or role)")
        p.add_argument("--note", default="")
    p = sub.add_parser("purge")
    p.add_argument("--days", type=int, default=CartConfig().retention_days)
    a = ap.parse_args()
    eng = connect(a.db)

    if a.cmd == "list":
        rows = list_checks(eng, None if a.all else "pending", a.min_severity)
        if not rows:
            print("no alerts")
        for r in rows:
            print(f"#{r['id']:<4} {r['event_at']:%Y-%m-%d %H:%M}  {r['severity']:6s} {r['status']:9s} {r['alert_text']}")
    elif a.cmd == "show":
        rows = [r for r in list_checks(eng, None, limit=100000) if r["id"] == a.id]
        if not rows:
            raise SystemExit(f"no check {a.id}")
        r = rows[0]
        print(r["alert_text"])
        print(f"status {r['status']}" + (f" by {r['decided_by']} at {r['decided_at']}: {r['staff_note']}"
                                         if r["decided_by"] else ""))
        print(f"clip: {r['clip_path'] or '(none)'}  seconds {r['t_from']}-{r['t_to']} of the video")
        if r["video_id"] is not None:
            for i in customer_cart(eng, r["video_id"], r["customer"]):
                print(f"  item {i['item_no']}: {i['camera_label']:10s} {i['status']:10s} evidence {i['evidence']:11s} "
                      f"picked {i['picked_at'] or '-'}")
        d = r["details"] if isinstance(r["details"], dict) else json.loads(r["details"])
        for b in d["bills"]:
            print(f"  bill {b['bill_no']} ({b['link']}: {b['link_note']})")
            for l in b["lines"]:
                print(f"    {l['qty']} x {l['name']}")
    elif a.cmd in ("approve", "dismiss"):
        d = "approved" if a.cmd == "approve" else "dismissed"
        decide(eng, a.id, d, a.by, a.note)
        print(f"alert {a.id}: {d} by {a.by}")
    elif a.cmd == "purge":
        n = purge(eng, a.days)
        print(f"deleted {n} videos older than {a.days} days (approved alerts kept)")


if __name__ == "__main__":
    main()
