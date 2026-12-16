"""Step 6 demo with made-up Step 4/5 output: no video, no GPU, no database server.

    python -m backend.cart.demo
    python -m backend.cart.demo --db postgresql+psycopg://drishti:drishti@localhost:5432/drishticart
    python -m backend.cart.staff list

Writes a fake 5-minute video's events.csv, people.csv, meta.json and a bills
file to data/processed/demo_step6/, then runs Step 6 on them. The shop:
1280x720 camera, shelves on the left, counter on the right (customer side
x 65-100%, y 30-100%), shopkeeper behind it (x 80-100%, y 0-30%).

  Customer 1  2 items (one labelled "bottle"), billed 2           -> ok
  Customer 2  3 items, billed 2                                   -> medium: 1 not scanned
  Customer 3  2 items, hides 1 in a bag (both steps saw it), billed 1 -> high: hidden + not billed
  Customer 4  1 item, hides it (hands only, Step 5), billed 1     -> ok: hidden but paid
  Customer 5  picks 1, puts it back, picks another, billed 1      -> ok
  Customer 6  1 item, never comes to the counter                  -> low: no bill
  Customer 7  1 item + 1 from hand movement only, billed 1        -> low: unconfirmed
  Customer 8  walks past the counter, nothing picked              -> nothing
  Person 9    shopkeeper restocking behind the counter            -> ignored as staff
"""
import argparse
import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

from .config import CartConfig
from .run import run

W, H, FPS, DUR = 1280, 720, 25.0, 300.0
START = datetime(2026, 12, 15, 17, 40, 0)
SHELF, COUNTER, STAFF, DOOR = (0.25, 0.55), (0.75, 0.62), (0.9, 0.15), (0.5, 0.95)

# customer: (enter t, leave t, [(from t, to t, place)])
PEOPLE = {
    1: (5, 60, [(5, 44, SHELF), (44, 58, COUNTER)]),
    2: (30, 122, [(30, 99, SHELF), (99, 120, COUNTER)]),
    3: (60, 170, [(60, 149, SHELF), (149, 168, COUNTER)]),
    4: (100, 200, [(100, 179, SHELF), (179, 198, COUNTER)]),
    5: (130, 230, [(130, 209, SHELF), (209, 228, COUNTER)]),
    6: (170, 240, [(170, 238, SHELF), (238, 240, DOOR)]),
    7: (200, 292, [(200, 269, SHELF), (269, 290, COUNTER)]),
    8: (108, 125, [(108, 114, DOOR), (114, 117, COUNTER), (117, 125, DOOR)]),
    9: (0, 300, [(0, 300, STAFF)]),
}

# t, source, type, customer, product track, label, p
EVENTS = [
    (12.0, "step4", "pick", 1, 11, "bottle", None), (12.4, "step5", "pick", 1, None, "", 0.81),
    (20.0, "step4", "pick", 1, 12, "product", None),
    (40.0, "step4", "pick", 2, 21, "product", None), (50.0, "step4", "pick", 2, 22, "product", None),
    (62.0, "step4", "pick", 2, 23, "product", None), (62.6, "step5", "pick", 2, None, "", 0.74),
    (70.0, "step4", "pick", 3, 31, "product", None), (70.3, "step5", "pick", 3, None, "", 0.77),
    (77.6, "step5", "conceal", 3, None, "", 0.88), (78.0, "step4", "conceal", 3, 31, "product", None),
    (90.0, "step4", "pick", 3, 32, "product", None),
    (100.0, "step4", "pick", 9, 91, "product", None),          # shopkeeper restocking
    (110.0, "step4", "pick", 4, 41, "product", None), (125.0, "step5", "conceal", 4, None, "", 0.71),
    (140.0, "step4", "pick", 5, 51, "product", None), (150.0, "step4", "putback", 5, 51, "product", None),
    (160.0, "step4", "pick", 5, 52, "product", None),
    (180.0, "step4", "pick", 6, 61, "product", None),
    (215.0, "step5", "pick", 7, None, "", 0.66), (230.0, "step4", "pick", 7, 71, "product", None),
]

# bill_no, seconds into the video, [(item, qty, price)]
BILLS = [
    ("B-101", 57, [("Bisleri Water 1L", 1, 20), ("Parle-G Biscuit 100g", 1, 10)]),
    ("B-102", 118, [("Amul Butter 100g", 1, 58), ("Maggi Noodles 70g", 1, 14)]),
    ("B-103", 167, [("Tata Salt 1kg", 1, 28)]),
    ("B-104", 197, [("Cadbury Dairy Milk 50g", 1, 45)]),
    ("B-105", 227, [("Surf Excel 500g", 1, 72)]),
    ("B-106", 288, [("Britannia Good Day 75g", 1, 20)]),
    ("B-099", -3600, [("Old bill from an hour before the video", 1, 5)]),  # ignored: outside the video
]


def write_inputs(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "events.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t", "source", "type", "person", "product", "label", "p"])
        for t, src, typ, c, q, lab, p in EVENTS:
            w.writerow([int(t * FPS), t, src, typ, c, "" if q is None else q, lab, "" if p is None else p])
    with open(folder / "people.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t", "customer", "x1", "y1", "x2", "y2"])
        step = 1 / 5                                     # 5 rows a second is plenty for linking
        for c, (t0, t1, path) in PEOPLE.items():
            k = 0
            while t0 + k * step <= t1:
                t = round(t0 + k * step, 2)
                place = next((pl for a, b, pl in path if a <= t <= b), path[-1][2])
                cx, cy = place[0] * W, place[1] * H
                w.writerow([int(t * FPS), t, c, round(cx - 50, 1), round(cy - 150, 1), round(cx + 50, 1), round(cy + 150, 1)])
                k += 1
    (folder / "meta.json").write_text(json.dumps({"video": "demo_step6.mp4", "fps": FPS, "frames": int(DUR * FPS),
                                                  "width": W, "height": H}, indent=2))
    with open(folder / "bills.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bill_no", "time", "item", "qty", "price", "customer"])
        for no, t, lines in BILLS:
            for name, q, p in lines:
                w.writerow([no, (START + timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M:%S"), name, q, p, ""])
    return folder


def demo_config():
    return CartConfig(counter_zone=(0.65, 0.3, 1.0, 1.0), staff_zone=(0.8, 0.0, 1.0, 0.3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default=None)
    ap.add_argument("--folder", default="data/processed/demo_step6")
    ap.add_argument("--out", default="results/cart/demo_step6")
    a = ap.parse_args()
    folder = write_inputs(a.folder)
    run(folder, folder / "bills.csv", START, demo_config(), a.db, a.out, camera="demo_cam")


if __name__ == "__main__":
    main()
