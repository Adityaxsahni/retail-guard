"""Step 7 demo: the Step 6 made-up shop again, but as if the camera could name
products (a product classifier on top of Step 4), with bills printed the way
kirana billing software prints them (short forms, Hinglish, sizes).

    python -m nlp.demo                 # SQLite, nothing to set up
    python -m nlp.demo --lang hi       # alerts in Hindi
    python -m nlp.ask "unscanned items today" --now "2026-12-15 18:00"

It shows:
  1. the NER reading each bill line (PRL G BISC 100G -> Parle-G biscuit 100 g),
  2. Step 6 in `name` mode with the Step 7 FuzzyMatcher vs the Step 6
     SimpleMatcher (word list): how many false "not scanned" alerts each gives,
  3. the alert text in English / Hindi / Hinglish,
  4. sample plain-language questions answered from the database.

The camera labels here are MADE UP: the fine-tuned Step 4 detector has one
class, "product". With real "product" labels, Step 6 stays in `count` mode and
Step 7 still writes the alerts and answers the questions.
"""
import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path

from backend.cart import demo as d6
from backend.cart.billing import link_bills, load_bills, in_video, staff_ids
from backend.cart.cart import build_carts
from backend.cart.events import load_events, load_people
from backend.cart.match import SimpleMatcher, compare
from backend.cart.run import run

from .alerts import write_alert, writer
from .matcher import FuzzyMatcher
from .ner import canonical
from .query import ask

# product track -> camera label, as a product classifier might name it
LABELS = {11: "bottle", 12: "parle_g", 21: "amul_butter", 22: "maggi_noodles", 23: "good_day",
          31: "dairy_milk", 32: "tata_salt", 91: "product", 41: "dairy_milk", 51: "surf_excel",
          52: "surf_excel", 61: "kurkure", 71: "good_day"}
# the same bills as the Step 6 demo, printed like a kirana POS
BILLS = [
    ("B-101", 57, [("BISLERI WTR 1LTR", 1, 20), ("PRL G BISC 100G", 1, 10)]),
    ("B-102", 118, [("AMUL BTR 100G", 1, 58), ("MAGGI 2MIN NDL MSL 70G", 1, 14)]),
    ("B-103", 167, [("TATA NAMAK 1KG", 1, 28)]),
    ("B-104", 197, [("CDBRY DM 50G", 1, 45)]),
    ("B-105", 227, [("SURF EXL 500G", 1, 72)]),
    ("B-106", 288, [("BRIT GD DAY 75G", 1, 20)]),
]
QUESTIONS = ["unscanned items today", "how many alerts today?", "hidden items after 5:40 pm",
             "what did customer 2 pick?", "pending high alerts", "kya aaj kuch chhupaya gaya?",
             "Good Day alerts this week", "bill B-102", "which hour had the most alerts this week"]
NOW = datetime(2026, 12, 15, 18, 0, 0)


def write_inputs(folder):
    folder = d6.write_inputs(folder)
    rows = list(csv.DictReader(open(folder / "events.csv")))
    for r in rows:
        if r["source"] == "step4" and r["product"]:
            r["label"] = LABELS.get(int(r["product"]), r["label"])
    with open(folder / "events.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(folder / "bills.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bill_no", "time", "item", "qty", "price", "customer"])
        for no, t, lines in BILLS:
            for name, q, p in lines:
                w.writerow([no, (d6.START + timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M:%S"), name, q, p, ""])
    return folder


def matcher_comparison(folder, cfg):
    """Count false 'not scanned' items in name mode, Step 6 word list vs Step 7 NER + fuzzy."""
    events, people = load_events(folder), load_people(folder)
    staff = staff_ids(people, cfg, d6.W, d6.H)
    carts = build_carts(events, cfg, skip=staff)
    bills = in_video(load_bills(folder / "bills.csv", day=d6.START), d6.START, d6.DUR)
    link_bills(bills, people, d6.START, cfg, d6.W, d6.H, skip=staff, carts=carts)
    out = {}
    for name, m in (("Step 6 SimpleMatcher", SimpleMatcher()), ("Step 7 FuzzyMatcher", FuzzyMatcher())):
        n = 0
        for cust, items in carts.items():
            lines = [l for b in bills if b.customer == cust for l in b.lines]
            if lines:
                n += len(compare(items, lines, cfg, m).unscanned)
        out[name] = n
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=None)
    ap.add_argument("--lang", choices=["en", "hi", "hinglish"], default="en")
    ap.add_argument("--folder", default="data/processed/demo_step7")
    ap.add_argument("--out", default="results/cart/demo_step7")
    a = ap.parse_args()
    folder = write_inputs(a.folder)
    cfg = d6.demo_config()
    cfg.match_mode = "name"

    print("1. Bill lines read by the NER")
    for _, _, lines in BILLS:
        for name, _, _ in lines:
            print(f"   {name:24s} -> {canonical(name)}")

    print("\n2. Name mode: items wrongly called 'not scanned' (the truth is 1: customer 2's Good Day)")
    for k, v in matcher_comparison(folder, cfg).items():
        print(f"   {k:22s} {v}")

    print("\n3. Step 6 with the Step 7 matcher and alert text")
    res = run(folder, folder / "bills.csv", d6.START, cfg, a.db, a.out, camera="demo_cam",
              name="demo_step7", matcher=FuzzyMatcher(), writer=writer(a.lang), clips=False)
    for c in res["checks"]:
        r = c["row"]
        if r["kind"] != "ok":
            print(f"\n   [{r['severity']}] check {c['id']}")
            for lang in ("en", "hi", "hinglish"):
                print(f"   {lang:8s} {write_alert(r, lang)}")

    print(f"\n4. Questions (as if it were {NOW:%d %b %Y %I:%M %p})")
    for q in QUESTIONS:
        ans = ask(res["engine"], q, now=NOW)
        print(f"\n   Q: {q}\n   A: {ans.text}")
        for line in ans.table_lines(limit=6):
            print("      " + line)
    print(f"\nTry your own: python -m nlp.ask \"...\" --now \"{NOW:%Y-%m-%d %H:%M}\"")


if __name__ == "__main__":
    main()
