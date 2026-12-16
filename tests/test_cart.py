"""Step 6 checks: virtual cart rules, bill linking, cart vs bill matching, the
database (SQLite here; set DRISHTICART_TEST_PG to a PostgreSQL URL to run the
same end-to-end check on PostgreSQL), staff decisions and clip cutting.

    python -m pytest tests/test_cart.py -q
    python tests/test_cart.py
    DRISHTICART_TEST_PG=postgresql+psycopg://drishti:drishti@localhost:5432/drishticart python tests/test_cart.py
"""
import os
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.cart import db as cdb  # noqa: E402
from backend.cart.billing import Bill, BillLine, link_bills, load_bills, staff_ids  # noqa: E402
from backend.cart.cart import CONCEALED, IN_CART, PUT_BACK, build_carts  # noqa: E402
from backend.cart.config import CartConfig  # noqa: E402
from backend.cart.demo import START, demo_config, write_inputs  # noqa: E402
from backend.cart.match import NameMatcher, SimpleMatcher, compare  # noqa: E402
from backend.cart.run import run  # noqa: E402


def ev(t, src, typ, c, q=None, label="product", p=None):
    return {"t": t, "source": src, "type": typ, "customer": c, "product": q,
            "label": label if src == "step4" else "", "p": p}


# ----------------------------------------------------------------- cart rules
def test_pick_putback_repick():
    carts = build_carts([ev(1, "step4", "pick", 1, 5), ev(4, "step4", "putback", 1, 5),
                         ev(9, "step4", "pick", 1, 5)])
    st = [i.status for i in carts[1]]
    assert st == [PUT_BACK, IN_CART], st


def test_step4_and_step5_pick_fuse_into_one_item():
    carts = build_carts(sorted([ev(10, "step4", "pick", 2, 7), ev(11.5, "step5", "pick", 2, p=0.8)],
                               key=lambda e: e["t"]))
    assert len(carts[2]) == 1 and carts[2][0].evidence == ["track", "pose"]


def test_step5_pick_far_from_step4_is_its_own_pose_only_item():
    carts = build_carts([ev(10, "step4", "pick", 2, 7), ev(30, "step5", "pick", 2, p=0.7)])
    assert [i.evidence for i in carts[2]] == [["track"], ["pose"]]
    assert carts[2][1].label == "unknown"


def test_pose_conceal_marks_latest_item():
    carts = build_carts([ev(10, "step4", "pick", 3, 1), ev(20, "step4", "pick", 3, 2),
                         ev(26, "step5", "conceal", 3, p=0.9)])
    assert [i.status for i in carts[3]] == [IN_CART, CONCEALED]


def test_step4_conceal_without_pick_adds_item():
    carts = build_carts([ev(5, "step4", "conceal", 4, 9)])
    assert carts[4][0].status == CONCEALED and carts[4][0].t_pick is None


def test_pose_conceal_with_empty_cart_adds_unknown_item():
    carts = build_carts([ev(5, "step5", "conceal", 4, p=0.9)])
    assert carts[4][0].status == CONCEALED and carts[4][0].label == "unknown"


def test_staff_are_skipped():
    carts = build_carts([ev(1, "step4", "pick", 9, 1), ev(2, "step4", "pick", 1, 2)], skip={9})
    assert list(carts) == [1]


# ------------------------------------------------------------------- matching
def items(*kinds):
    """items("pick", "conceal") -> customer 1 picks two products and hides the second."""
    evs = []
    for k, kind in enumerate(kinds):
        evs.append(ev(10 * k, "step4", "pick", 1, k))
        if kind == "conceal":
            evs.append(ev(10 * k + 2, "step4", "conceal", 1, k))
    return build_carts(evs)[1]


def test_count_mode_concealed_item_is_the_one_left_unbilled():
    res = compare(items("pick", "conceal"), [BillLine("Tata Salt", 1)])
    assert len(res.concealed_unpaid) == 1 and not res.unscanned and res.severity == "high"


def test_concealed_but_paid_is_no_alert():
    res = compare(items("conceal"), [BillLine("Dairy Milk", 1)])
    assert res.missing == 0 and len(res.concealed_paid) == 1 and res.severity == "none"


def test_quantity_counts_units():
    res = compare(items("pick", "pick", "pick"), [BillLine("Maggi", 2)])
    assert (res.picked, res.scanned, len(res.unscanned)) == (3, 2, 1)


def test_name_mode_uses_labels():
    cfg = CartConfig(match_mode="name")
    res = compare(items("pick", "pick"), [BillLine("Bisleri Water 1L", 1), BillLine("Parle-G", 1)], cfg)
    # labels are "product": name mode cannot pair them with anything
    assert len(res.unscanned) == 2
    its = items("pick", "pick")
    its[0].label, its[1].label = "bottle", "banana"
    res = compare(its, [BillLine("Bisleri Water 1L", 1), BillLine("Parle-G", 1)], cfg)
    assert [p[1] for p in res.pairs] == ["Bisleri Water 1L"] and len(res.unscanned) == 1
    assert res.extra_billed == ["Parle-G"]


def test_simple_matcher_scores():
    m = SimpleMatcher()
    assert m.score("bottle", "Bisleri Water 1L") == 0.8
    assert m.score("product", "anything") == 0.5
    assert m.score("banana", "Parle-G") == 0.0
    assert m.score("book", "Classmate Notebook") >= 0.8


def test_step7_matcher_hook():
    class Always(NameMatcher):
        def score(self, a, b):
            return 0.95
    res = compare(items("pick"), [BillLine("x", 1)], CartConfig(match_mode="name"), matcher=Always())
    assert res.pairs[0][2] == 0.95 and res.missing == 0


# -------------------------------------------------------------------- billing
def test_bill_file_and_linking(tmp=None):
    tmp = Path(tmp or tempfile.mkdtemp())
    (tmp / "b.csv").write_text("bill_no,time,item,qty,price,customer\n"
                               "A1,17:41:00,Salt,1,28,\nA1,17:41:00,Sugar,2,45,\n"
                               "A2,2026-12-15 17:42:00,Oil,1,150,5\n")
    day = datetime(2026, 12, 15, 17, 40)
    bills = load_bills(tmp / "b.csv", day)
    assert [b.units for b in bills] == [3, 1] and bills[0].time == datetime(2026, 12, 15, 17, 41)
    assert bills[1].customer == 5 and bills[1].link == "manual"
    # two people at the counter before A1 (t=60 s): customer 2 stays longer
    people = {1: [(t, 900, 300, 1000, 600) for t in range(50, 55)],
              2: [(t, 900, 300, 1000, 600) for t in range(35, 62)],
              3: [(t, 100, 300, 200, 600) for t in range(0, 70)]}      # at the shelf, not the counter
    cfg = CartConfig(counter_zone=(0.65, 0.3, 1, 1))
    link_bills(bills, people, day, cfg, 1280, 720)
    assert bills[0].customer == 2 and bills[0].link == "counter_zone"
    assert bills[1].customer == 5                                     # manual link is kept
    assert staff_ids({7: [(0, 1100, 0, 1200, 200)] * 10}, CartConfig(staff_zone=(0.8, 0, 1, 0.4)), 1280, 720) == {7}


# ------------------------------------------------------ end to end + database
EXPECT = {1: ("ok", "none"), 2: ("mismatch", "medium"), 3: ("mismatch", "high"), 4: ("ok", "none"),
          5: ("ok", "none"), 6: ("no_bill", "low"), 7: ("mismatch", "low")}


def _demo(url, tmp):
    folder = write_inputs(Path(tmp) / "in")
    return run(folder, folder / "bills.csv", START, demo_config(), url, Path(tmp) / "out", camera="demo", quiet=True)


def check_end_to_end(url, tmp):
    r = _demo(url, tmp)
    got = {c["row"]["customer"]: (c["row"]["kind"], c["row"]["severity"]) for c in r["checks"]}
    assert got == EXPECT, got
    eng = r["engine"]
    pend = cdb.list_checks(eng, "pending")
    assert sorted(x["customer"] for x in pend) == [2, 3, 6, 7]
    assert all(x["decided_by"] is None for x in pend)          # nothing decided by the program
    high = [x for x in pend if x["customer"] == 3][0]
    assert high["details"]["concealed_unpaid"] and high["picked"] == 2 and high["scanned"] == 1
    cart3 = cdb.customer_cart(eng, r["video_id"], 3)
    assert [c["status"] for c in cart3] == ["concealed", "in_cart"]
    # staff decisions
    for bad in (("maybe", "owner"), ("approved", "")):
        try:
            cdb.decide(eng, high["id"], *bad)
            raise AssertionError("bad decision accepted")
        except ValueError:
            pass
    cdb.decide(eng, high["id"], "approved", "Ramesh", "found in bag, billed")
    # re-running the same video replaces carts and bills but keeps the staff decision
    r2 = _demo(url, tmp)
    rows = cdb.list_checks(eng, None, limit=1000)
    vid_rows = [x for x in rows if x["video_id"] == r2["video_id"]]
    assert len(vid_rows) == 7, len(vid_rows)
    kept = [x for x in vid_rows if x["customer"] == 3][0]
    assert kept["status"] == "approved" and kept["decided_by"] == "Ramesh"
    # purge keeps approved alerts only
    assert cdb.purge(eng, days=-1) == 1
    left = cdb.list_checks(eng, None, limit=1000)
    assert [x["status"] for x in left] == ["approved"] and left[0]["video_id"] is None
    assert (Path(tmp) / "out" / "report.md").exists()


def test_end_to_end_sqlite():
    tmp = tempfile.mkdtemp()
    check_end_to_end(f"sqlite:///{tmp}/t.db", tmp)


def test_end_to_end_postgres():
    url = os.environ.get("DRISHTICART_TEST_PG")
    if not url:
        print("  (skipped: set DRISHTICART_TEST_PG to test PostgreSQL)")
        return
    eng = cdb.connect(url)
    cdb.meta.drop_all(eng)
    check_end_to_end(url, tempfile.mkdtemp())


def test_clip_cut():
    import cv2
    import numpy as np
    tmp = Path(tempfile.mkdtemp())
    wr = cv2.VideoWriter(str(tmp / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for k in range(100):
        wr.write(np.full((48, 64, 3), k, np.uint8))
    wr.release()
    from backend.cart.alerts import cut_clip
    p = cut_clip(tmp / "overlay.mp4", 2.0, 4.0, tmp / "c.mp4")
    cap = cv2.VideoCapture(str(p))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 21


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
