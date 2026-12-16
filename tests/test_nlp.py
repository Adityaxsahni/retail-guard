"""Step 7 checks: NER, product-name matcher, alert text, time words, question
reading and answering on a real database (SQLite here; set DRISHTICART_TEST_PG
to a PostgreSQL URL to run the end-to-end check there too).

    python -m pytest tests/test_nlp.py -q
    python tests/test_nlp.py
"""
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.cart import db as cdb  # noqa: E402
from backend.cart.billing import BillLine  # noqa: E402
from backend.cart.cart import CONCEALED, CartItem  # noqa: E402
from backend.cart.config import CartConfig  # noqa: E402
from backend.cart.match import SimpleMatcher, compare  # noqa: E402
from backend.cart.run import run  # noqa: E402
from nlp import demo as d7  # noqa: E402
from nlp.alerts import incident_report, write_alert, writer  # noqa: E402
from nlp.evaluate import DATA, eval_ner, eval_pairs, eval_queries  # noqa: E402
from nlp.lexicon import fold  # noqa: E402
from nlp.matcher import FuzzyMatcher  # noqa: E402
from nlp.ner import canonical, parse  # noqa: E402
from nlp.query import ask, parse_question  # noqa: E402
from nlp.timeparse import when  # noqa: E402

NOW = datetime(2026, 12, 15, 18, 0)
M = FuzzyMatcher()


# ------------------------------------------------------------------------ NER
def test_fold_hinglish_spellings():
    assert fold("cheeni") == fold("chini") == fold("chinee")
    assert fold("doodh") == fold("dudh")
    assert fold("makkhan") == fold("makhan")
    assert fold("mdh") == "mdh"                      # short forms keep their letters


def test_ner_short_forms_and_sizes():
    p = parse("PRL G BISC 100G")
    assert p.entities() == [("BRAND", "parle_g"), ("PRODUCT", "biscuit"), ("SIZE", "100 g")]
    assert p.tags == ["B-BRAND", "I-BRAND", "B-PRODUCT"]
    p = parse("AMUL BTR 100GM")
    assert p.brand == "amul" and p.categories == {"butter"} and p.guesses == {} or "btr" in str(p.tags)
    assert parse("MAGGI 2MIN NDL MSL 70G").categories == {"noodles"}
    assert parse("TTA SLT 1KG").brand == "tata"                     # letters-in-order guess
    assert parse("Cheeni 1/2 kg").size == (500.0, "g")
    p = parse("Lifebouy soap 4x100g")                               # spelling mistake + pack
    assert p.brand == "lifebuoy" and p.size == (100.0, "g") and p.pack == 4
    assert parse("Coca Cola 2.25 L").size == (2250.0, "ml")


def test_ner_longest_match_and_hindi():
    assert parse("Cadbury Dairy Milk 50g").brand == "dairy_milk"    # not the milk category
    assert parse("Cadbury Dairy Milk 50g").categories == set()
    assert parse("Tata Namak 1kg").categories == {"salt"}
    p = parse("अमूल दूध 500ml")
    assert p.brand == "amul" and p.categories == {"milk"}
    assert parse("product").generic and parse("bottle").container


def test_canonical_names():
    assert canonical("PRL G BISC 100G") == "Parle-G biscuit 100 g"
    assert canonical("BISLERI WTR 1LTR") == "Bisleri water 1 L"
    assert canonical("Lifebouy soap 4x100g") == "Lifebuoy soap 100 g x4"


# -------------------------------------------------------------------- matcher
def test_matcher_rules():
    assert M.score("parle_g", "PRL G BISC 100G") >= 0.9
    assert M.score("parle_g", "BRIT GD DAY 75G") < 0.2              # other company
    assert M.score("good_day", "Britannia Marie Gold") < 0.6        # same company, other line
    assert M.score("britannia biscuit", "BRIT GD DAY 75G") >= 0.6   # company vs its line
    assert M.score("tata_salt", "Tata Tea Premium 250g") < 0.6      # same brand, other kind
    assert M.score("milk", "Doodh 500ml") >= 0.6                    # Hinglish
    assert M.score("milk", "Cadbury Dairy Milk 50g") < 0.6
    assert M.score("bottle", "Thums Up 750ml") >= 0.6               # COCO label
    assert M.score("bottle", "Parle-G Biscuit 100g") < 0.6
    assert M.score("product", "anything at all") == 0.5             # same as Step 6 for count mode
    assert M.score("gowardhan_ghee", "Amul Ghee 1L") < 0.6          # unknown brand vs known brand
    assert M.score("rajdhani_besan", "RAJDHANI BESAN 500G") >= 0.6  # brand not in the lexicon
    assert M.score("amul_butter_100g", "AMUL BTR 500G") < M.score("amul_butter_100g", "AMUL BTR 100G")


def _item(no, label, status="in_cart", t=10.0):
    it = CartItem(no, 1, label, evidence=["track"], t_pick=t)
    if status == CONCEALED:
        it.status, it.t_conceal = CONCEALED, t + 2
    return it


def test_matcher_in_step6_name_mode():
    items = [_item(1, "amul_butter"), _item(2, "maggi_noodles", t=20), _item(3, "good_day", t=30)]
    lines = [BillLine("AMUL BTR 100G", 1), BillLine("MAGGI 2MIN NDL MSL 70G", 1)]
    cfg = CartConfig(match_mode="name")
    fuzzy = compare(items, lines, cfg, M)
    assert [i.label for i in fuzzy.unscanned] == ["good_day"] and not fuzzy.extra_billed
    simple = compare(items, lines, cfg, SimpleMatcher())
    assert len(simple.unscanned) == 3                              # the word list cannot read the bill


def test_evaluation_sets():
    ner, _ = eval_ner(DATA / "ner_gold.csv")
    assert ner["all"]["f1"] >= 0.95
    for f in ("match_pairs.csv", "match_pairs_unseen.csv"):
        res, n, _ = eval_pairs(DATA / f, {"s6": SimpleMatcher(), "Step 7": M})
        assert res["Step 7"]["accuracy"] >= 0.9 and res["Step 7"]["accuracy"] > res["s6"]["accuracy"], f
    for f in ("queries_gold.yaml", "queries_unseen.yaml"):
        q, _ = eval_queries(DATA / f)
        assert q["exact"] >= 0.9, f


# --------------------------------------------------------------------- alerts
def _row(kind="mismatch", **kw):
    d = {"start": "2026-12-15 17:40:00", "items": [
        {"item_no": 1, "label": "product", "status": "in_cart", "evidence": ["track"], "t_pick": 60.0},
        {"item_no": 2, "label": "product", "status": "in_cart", "evidence": ["track"], "t_pick": 90.0}],
        "bills": [{"bill_no": "B-7", "lines": [{"name": "PRL G BISC 100G", "qty": 1}]}],
        "unscanned": [2], "concealed_unpaid": [], "unconfirmed": [], "concealed_paid": []}
    d.update(kw.pop("details", {}))
    row = {"customer": 14, "kind": kind, "severity": "medium", "picked": 2, "scanned": 1, "bill_nos": "B-7",
           "event_at": datetime(2026, 12, 15, 17, 42), "details": d}
    row.update(kw)
    return row


def test_alert_sentence_matches_the_plan():
    s = write_alert(_row())
    assert s.startswith("Customer 14 picked 2 items and scanned 1 at 5:42 pm (bill B-7).")
    assert "cannot tell which one" in s and "Billed: Parle-G biscuit 100 g" in s
    assert s.endswith("Please check the clip before doing anything.")
    hi, hg = write_alert(_row(), "hi"), write_alert(_row(), "hinglish")
    assert "ग्राहक 14" in hi and "शाम 5:42 बजे" in hi and "क्लिप" in hi
    assert hg.startswith("Customer 14 ne 2 items uthaye aur 1 scan hua")
    for text in (s, hi, hg):                                         # never an accusation
        assert not any(w in text.lower() for w in ("thief", "stole", "chor", "चोर"))


def test_alert_names_items_and_hidden_times():
    r = _row(details={"items": [{"item_no": 1, "label": "dairy_milk", "status": "concealed", "evidence": ["track"],
                                 "t_pick": 60.0, "t_conceal": 68.0}],
                      "unscanned": [], "concealed_unpaid": [1]}, severity="high", picked=1, scanned=0)
    s = write_alert(r)
    assert "Dairy Milk, picked 5:41 pm, hidden 5:41 pm" in s and "bag or pocket" in s
    ok = _row(kind="ok", details={"unscanned": [], "concealed_paid": [1]}, scanned=2)
    assert "No issue. 1 item went into a bag or pocket but was billed." in write_alert(ok)
    nb = _row(kind="no_bill", bill_nos="", details={"bills": []})
    assert "no bill was linked" in write_alert(nb)


def test_incident_report_sections():
    md = incident_report(dict(_row(), id=5, status="pending"), {"name": "cam1_1215", "camera": "cam1"})
    for part in ("# Incident report: check 5", "## What the camera saw", "## Bill", "PRL G BISC 100G",
                 "Parle-G biscuit 100 g", "not a finding"):
        assert part in md, part


# ----------------------------------------------------------------- time words
def test_time_words():
    w, _ = when("alerts kal shaam", NOW)
    assert (w.start, w.end) == (datetime(2026, 12, 14, 16), datetime(2026, 12, 14, 20))
    w, rest = when("hidden items after 5:40 pm", NOW)
    assert w.start == datetime(2026, 12, 15, 17, 40) and "hidden" in rest
    w, _ = when("between 5 and 6 pm", NOW)
    assert (w.start.hour, w.end.hour) == (17, 18)
    w, _ = when("on 14 dec", NOW)
    assert w.start == datetime(2026, 12, 14)
    w, _ = when("this week", NOW)                   # 15 Dec 2026 is a Tuesday
    assert w.start == datetime(2026, 12, 14)
    assert when("everything", NOW)[0].start is None


def test_question_reading():
    q = parse_question("unscaned items today", NOW)
    assert q.target == "items" and q.kinds == {"unbilled"} and q.corrections == {"unscaned": "unscanned"}
    q = parse_question("what did customer 14 pick?", NOW)
    assert q.target == "cart" and q.customer == 14
    q = parse_question("Good Day alerts this week", NOW)
    assert q.target == "alerts" and q.product == "good day"
    q = parse_question("kya aaj kuch chhupaya gaya?", NOW)
    assert q.kinds == {"hidden"} and q.window.start == datetime(2026, 12, 15)


# --------------------------------------------------------------- end to end
def _end_to_end(url):
    tmp = Path(tempfile.mkdtemp())
    folder = d7.write_inputs(tmp / "in")
    cfg = d7.d6.demo_config()
    cfg.match_mode = "name"
    res = run(folder, folder / "bills.csv", d7.d6.START, cfg, url, tmp / "out", camera="test_cam",
              name="test_step7", matcher=M, writer=writer("en"), clips=False, quiet=True)
    eng = res["engine"]
    by_cust = {c["row"]["customer"]: c for c in res["checks"]}
    assert by_cust[2]["row"]["kind"] == "mismatch" and "Good Day" in by_cust[2]["row"]["alert_text"]
    assert by_cust[3]["row"]["severity"] == "high" and "Dairy Milk" in by_cust[3]["row"]["alert_text"]
    assert by_cust[1]["row"]["kind"] == "ok" and by_cust[5]["row"]["kind"] == "ok"
    a = ask(eng, "unscanned items today", now=NOW)
    assert len(a.rows) == 4 and a.text.startswith("4 items may not have been billed today")
    assert {r["item"] for r in a.rows} >= {"Good Day", "Dairy Milk", "Kurkure"}
    assert ask(eng, "how many alerts today?", now=NOW).text.startswith("4 alerts today")
    assert ask(eng, "bill B-102", now=NOW).rows[0]["customer"] == 2
    assert len(ask(eng, "what did customer 2 pick?", now=NOW).rows) == 3
    assert len(ask(eng, "alerts yesterday", now=NOW).rows) == 0
    # staff dismisses the Good Day alert: it leaves the default answer and is reported as left out
    cdb.decide(eng, by_cust[2]["id"], "dismissed", "test", "paid at second counter")
    a = ask(eng, "unscanned items today", now=NOW)
    assert len(a.rows) == 3 and "1 dismissed by staff as a false alarm" in a.text
    assert len(ask(eng, "false alarms today", now=NOW).rows) == 1
    return eng


def test_end_to_end_sqlite():
    _end_to_end(f"sqlite:///{tempfile.mkdtemp()}/t.db")


def test_end_to_end_postgres():
    url = os.environ.get("DRISHTICART_TEST_PG")
    if not url:
        print("  (skipped: set DRISHTICART_TEST_PG to a PostgreSQL URL)")
        return
    eng = cdb.connect(url)
    cdb.meta.drop_all(eng)
    _end_to_end(url)


def test_cli_commands():
    db = f"sqlite:///{tempfile.mkdtemp()}/cli.db"
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    out = subprocess.run([sys.executable, "-m", "nlp.demo", "--db", db, "--folder", tempfile.mkdtemp(),
                          "--out", tempfile.mkdtemp()], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "Step 7 FuzzyMatcher    1" in out.stdout
    out = subprocess.run([sys.executable, "-m", "nlp.ask", "--db", db, "--now", "2026-12-15 18:00", "--json",
                          "hidden items today"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0 and '"Dairy Milk"' in out.stdout, out.stderr
    out = subprocess.run([sys.executable, "-m", "nlp.report", "3", "--db", db], cwd=ROOT, env=env,
                         capture_output=True, text=True)
    assert out.returncode == 0 and "# Incident report: check 3" in out.stdout, out.stderr


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok    {name}")
            except Exception as e:                       # noqa: BLE001
                fails += 1
                print(f"FAIL  {name}: {e!r}")
    print(f"{'all passed' if not fails else f'{fails} failed'}")
    sys.exit(1 if fails else 0)
