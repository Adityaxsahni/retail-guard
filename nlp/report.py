"""Incident report for one alert (Markdown), written from the database.

    python -m nlp.report 3                       # print the report for check 3
    python -m nlp.report 3 --out reports/check_3.md
    python -m nlp.report --all-pending --out-dir reports/   # one file per pending alert
    python -m nlp.report 3 --alert-lang hi       # just the alert sentence, in Hindi

The report is a request to check, not a finding: it says so, and it shows the
staff decision when there is one.
"""
import argparse
from pathlib import Path

import sqlalchemy as sa

from backend.cart.config import db_url
from backend.cart.db import checks, connect, videos

from .alerts import LANGS, incident_report, write_alert


def load(eng, check_id=None, status=None):
    sel = sa.select(checks)
    if check_id is not None:
        sel = sel.where(checks.c.id == check_id)
    if status:
        sel = sel.where(checks.c.status == status)
    with eng.connect() as c:
        rows = [dict(r._mapping) for r in c.execute(sel.order_by(checks.c.id))]
        vids = {r.id: dict(r._mapping) for r in c.execute(sa.select(videos))}
    return [(r, vids.get(r["video_id"])) for r in rows]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("id", nargs="?", type=int)
    ap.add_argument("--all-pending", action="store_true")
    ap.add_argument("--alert-lang", choices=LANGS, default=None, help="print only the alert sentence in this language")
    ap.add_argument("--out", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--db", default=None, help=f"database URL (default {db_url()})")
    a = ap.parse_args()
    if a.id is None and not a.all_pending:
        ap.error("give a check id or --all-pending")
    eng = connect(a.db)
    found = load(eng, a.id, "pending" if a.all_pending else None)
    if not found:
        raise SystemExit("no such alert")
    for row, video in found:
        if a.alert_lang:
            print(write_alert(row, a.alert_lang))
            continue
        md = incident_report(row, video)
        if a.out_dir:
            p = Path(a.out_dir) / f"check_{row['id']}.md"
        elif a.out:
            p = Path(a.out)
        else:
            print(md)
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
