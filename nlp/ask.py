"""Ask the shop database a question in plain language (English or Hinglish).

    python -m nlp.ask "unscanned items today"
    python -m nlp.ask "how many alerts yesterday?"
    python -m nlp.ask "hidden items after 5 pm" --now "2026-12-15 18:00"   # pretend it is that time
    python -m nlp.ask "kal shaam kitne alert aaye" --json                   # for Step 8 / scripts
    python -m nlp.ask                                                       # type questions, empty line to stop

Database: $DRISHTICART_DB or --db (PostgreSQL URL), else the Step 6 SQLite file.
"""
import argparse
import json

from backend.cart.billing import parse_time
from backend.cart.config import db_url
from backend.cart.db import connect

from .matcher import FuzzyMatcher
from .query import ask


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="*")
    ap.add_argument("--db", default=None, help=f"database URL (default {db_url()})")
    ap.add_argument("--now", default=None, help='treat this as the current time, "YYYY-MM-DD HH:MM"')
    ap.add_argument("--json", action="store_true", help="print the answer as JSON")
    ap.add_argument("--rows", type=int, default=20, help="rows to print")
    a = ap.parse_args()
    eng, m = connect(a.db), FuzzyMatcher()
    now = parse_time(a.now) if a.now else None

    def one(q):
        ans = ask(eng, q, now=now, matcher=m)
        if a.json:
            print(json.dumps(ans.to_dict(), indent=2, ensure_ascii=False, default=str))
            return
        print(ans.text)
        print(f"  (I read this as: {ans.understood})")
        for line in ans.table_lines(a.rows):
            print("  " + line)

    if a.question:
        one(" ".join(a.question))
        return
    while True:
        try:
            q = input("ask> ").strip()
        except EOFError:
            break
        if not q:
            break
        one(q)
        print()


if __name__ == "__main__":
    main()
