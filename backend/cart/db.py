"""PostgreSQL storage (SQLite works too, same code) with SQLAlchemy Core.

Tables
  videos      one processed CCTV video: name, camera, wall-clock start
  cart_items  the virtual cart: one row per item a temporary customer id picked
  bills       bills printed at the counter while the video ran, and the linked id
  bill_lines  the scanned items of each bill
  checks      cart vs bill result per customer; the silent alert for staff,
              with Approve / Dismiss fields filled ONLY by a person (Step 8 UI)

No table has a face, image, name or phone number. A customer is
(video, temporary track id) and nothing more.
"""
from datetime import datetime, timedelta
from pathlib import Path

import sqlalchemy as sa

from .config import db_url

meta = sa.MetaData()

videos = sa.Table(
    "videos", meta,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("name", sa.String(200), nullable=False),
    sa.Column("camera", sa.String(60), nullable=False, server_default=""),
    sa.Column("started_at", sa.DateTime, nullable=False),
    sa.Column("duration_s", sa.Float),
    sa.Column("source_dir", sa.String(500)),
    sa.Column("processed_at", sa.DateTime, nullable=False),
    sa.UniqueConstraint("name", "camera", "started_at", name="uq_video"),
)

cart_items = sa.Table(
    "cart_items", meta,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("video_id", sa.Integer, sa.ForeignKey("videos.id", ondelete="CASCADE"), nullable=False, index=True),
    sa.Column("customer", sa.Integer, nullable=False),          # temporary ByteTrack id
    sa.Column("item_no", sa.Integer, nullable=False),
    sa.Column("camera_label", sa.String(80), nullable=False),
    sa.Column("status", sa.String(20), nullable=False),         # in_cart / put_back / concealed
    sa.Column("evidence", sa.String(40), nullable=False),       # "track", "pose", "track+pose"
    sa.Column("product_track", sa.Integer),
    sa.Column("t_pick", sa.Float), sa.Column("t_putback", sa.Float), sa.Column("t_conceal", sa.Float),
    sa.Column("picked_at", sa.DateTime),
    sa.Column("p_pose", sa.Float),
    sa.Index("ix_cart_customer", "video_id", "customer"),
)

bills = sa.Table(
    "bills", meta,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("video_id", sa.Integer, sa.ForeignKey("videos.id", ondelete="CASCADE"), index=True),
    sa.Column("bill_no", sa.String(60), nullable=False),
    sa.Column("billed_at", sa.DateTime, nullable=False),
    sa.Column("customer", sa.Integer),
    sa.Column("link", sa.String(20), nullable=False),           # manual / counter_zone / in_view / none
    sa.Column("link_note", sa.String(200)),
)

bill_lines = sa.Table(
    "bill_lines", meta,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("bill_id", sa.Integer, sa.ForeignKey("bills.id", ondelete="CASCADE"), nullable=False, index=True),
    sa.Column("name", sa.String(200), nullable=False),
    sa.Column("qty", sa.Integer, nullable=False),
    sa.Column("price", sa.Float),
)

checks = sa.Table(
    "checks", meta,
    sa.Column("id", sa.Integer, primary_key=True),
    sa.Column("video_id", sa.Integer, sa.ForeignKey("videos.id", ondelete="SET NULL"), index=True),
    sa.Column("customer", sa.Integer, nullable=False),
    sa.Column("bill_nos", sa.String(200), nullable=False, server_default=""),
    sa.Column("kind", sa.String(20), nullable=False),           # mismatch / no_bill / ok
    sa.Column("severity", sa.String(10), nullable=False),       # high / medium / low / none
    sa.Column("picked", sa.Integer, nullable=False),
    sa.Column("scanned", sa.Integer, nullable=False),
    sa.Column("n_unscanned", sa.Integer, nullable=False),
    sa.Column("n_concealed_unpaid", sa.Integer, nullable=False),
    sa.Column("n_unconfirmed", sa.Integer, nullable=False),
    sa.Column("alert_text", sa.Text, nullable=False),
    sa.Column("details", sa.JSON, nullable=False),
    sa.Column("event_at", sa.DateTime, nullable=False),
    sa.Column("t_from", sa.Float), sa.Column("t_to", sa.Float),
    sa.Column("clip_path", sa.String(500)),
    # staff decision: never filled by the program
    sa.Column("status", sa.String(12), nullable=False, server_default="pending"),  # pending / approved / dismissed / no_issue
    sa.Column("decided_by", sa.String(60)),
    sa.Column("decided_at", sa.DateTime),
    sa.Column("staff_note", sa.Text),
    sa.Column("created_at", sa.DateTime, nullable=False),
)


def connect(url=None, echo=False):
    url = db_url(url)
    if url.startswith("sqlite:///"):
        Path(url[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)
    eng = sa.create_engine(url, echo=echo, future=True)
    if eng.dialect.name == "sqlite":
        @sa.event.listens_for(eng, "connect")
        def _fk(dbapi, _):              # SQLite ignores foreign keys unless asked
            dbapi.execute("PRAGMA foreign_keys=ON")
    meta.create_all(eng)
    return eng


def save_video(eng, name, camera, started_at, duration_s, source_dir, carts, bill_list, results):
    """Replace everything stored for this video with the new run. Returns video id.
    results: list of dicts from run.make_checks (one per customer)."""
    now = datetime.now().replace(microsecond=0)
    with eng.begin() as c:
        old = c.execute(sa.select(videos.c.id).where(videos.c.name == name, videos.c.camera == camera,
                                                      videos.c.started_at == started_at)).scalar()
        decided = {}
        if old is not None:   # re-run: keep staff decisions already made, replace the rest
            for cid, cust in c.execute(sa.select(checks.c.id, checks.c.customer).where(
                    checks.c.video_id == old, checks.c.status.in_(("approved", "dismissed")))):
                decided[cust] = cid
            c.execute(checks.delete().where(checks.c.video_id == old,
                                            checks.c.status.in_(("pending", "no_issue"))))
            c.execute(checks.update().where(checks.c.video_id == old).values(video_id=None))
            c.execute(cart_items.delete().where(cart_items.c.video_id == old))
            ids = [r[0] for r in c.execute(sa.select(bills.c.id).where(bills.c.video_id == old))]
            if ids:
                c.execute(bill_lines.delete().where(bill_lines.c.bill_id.in_(ids)))
            c.execute(bills.delete().where(bills.c.video_id == old))
            c.execute(videos.delete().where(videos.c.id == old))
        vid = c.execute(videos.insert().values(name=name, camera=camera, started_at=started_at,
                                               duration_s=duration_s, source_dir=str(source_dir),
                                               processed_at=now)).inserted_primary_key[0]
        rows = []
        for cust, items in carts.items():
            for i in items:
                rows.append(dict(video_id=vid, customer=cust, item_no=i.item_no, camera_label=i.label,
                                 status=i.status, evidence="+".join(i.evidence), product_track=i.product_track,
                                 t_pick=i.t_pick, t_putback=i.t_putback, t_conceal=i.t_conceal,
                                 picked_at=(started_at + timedelta(seconds=i.t_pick)).replace(microsecond=0)
                                 if i.t_pick is not None else None, p_pose=i.p_pose))
        if rows:
            c.execute(cart_items.insert(), rows)
        for b in bill_list:
            bid = c.execute(bills.insert().values(video_id=vid, bill_no=b.bill_no, billed_at=b.time,
                                                  customer=b.customer, link=b.link,
                                                  link_note=b.link_note[:200])).inserted_primary_key[0]
            if b.lines:
                c.execute(bill_lines.insert(), [dict(bill_id=bid, name=l.name, qty=l.qty, price=l.price)
                                                for l in b.lines])
        if decided:
            c.execute(checks.update().where(checks.c.id.in_(list(decided.values()))).values(video_id=vid))
        for r in results:
            if r["row"]["customer"] in decided:      # staff already decided on this customer
                r["id"] = decided[r["row"]["customer"]]
                r["kept_decision"] = True
                continue
            r["id"] = c.execute(checks.insert().values(video_id=vid, created_at=now, **r["row"])).inserted_primary_key[0]
    return vid


def set_clip(eng, check_id, path):
    with eng.begin() as c:
        c.execute(checks.update().where(checks.c.id == check_id).values(clip_path=str(path)))


def list_checks(eng, status=None, min_severity=None, limit=100):
    order = {"high": 3, "medium": 2, "low": 1, "none": 0}
    q = sa.select(checks).order_by(checks.c.event_at.desc()).limit(limit)
    if status:
        q = q.where(checks.c.status == status)
    with eng.connect() as c:
        rows = [dict(r._mapping) for r in c.execute(q)]
    if min_severity:
        rows = [r for r in rows if order[r["severity"]] >= order[min_severity]]
    return rows


class AlreadyDecided(ValueError):
    """The alert was already approved or dismissed (the Step 8 dashboard never changes a decision)."""


def decide(eng, check_id, decision, by, note="", only_pending=False):
    """A staff member's decision. The ONLY way a check leaves 'pending'.
    only_pending=True (Step 8 dashboard): refuse to change a decision already made,
    checked inside the same UPDATE so two staff clicking at once cannot both win."""
    if decision not in ("approved", "dismissed"):
        raise ValueError("decision must be approved or dismissed")
    if not by:
        raise ValueError("say who decided (staff name or role)")
    cond = [checks.c.id == check_id, checks.c.kind != "ok"]
    if only_pending:
        cond.append(checks.c.status == "pending")
    with eng.begin() as c:
        n = c.execute(checks.update().where(*cond)
                      .values(status=decision, decided_by=by, staff_note=note,
                              decided_at=datetime.now().replace(microsecond=0))).rowcount
        if n == 0 and only_pending:
            r = c.execute(sa.select(checks.c.status, checks.c.decided_by, checks.c.kind)
                          .where(checks.c.id == check_id)).first()
            if r is not None and r.kind != "ok":
                raise AlreadyDecided(f"alert {check_id} was already {r.status} by {r.decided_by}")
    if n == 0:
        raise ValueError(f"no alert with id {check_id}")


def customer_cart(eng, video_id, customer):
    with eng.connect() as c:
        return [dict(r._mapping) for r in c.execute(
            sa.select(cart_items).where(cart_items.c.video_id == video_id, cart_items.c.customer == customer)
            .order_by(cart_items.c.item_no))]


def purge(eng, days):
    """Delete videos (with carts, bills, pending/dismissed/no-issue checks) older than `days`.
    Approved checks are kept (staff confirmed something happened) until deleted by hand."""
    cut = datetime.now() - timedelta(days=days)
    with eng.begin() as c:
        old = [r[0] for r in c.execute(sa.select(videos.c.id).where(videos.c.started_at < cut))]
        if not old:
            return 0
        c.execute(checks.delete().where(checks.c.video_id.in_(old), checks.c.status != "approved"))
        c.execute(checks.update().where(checks.c.video_id.in_(old)).values(video_id=None))
        c.execute(cart_items.delete().where(cart_items.c.video_id.in_(old)))
        bids = [r[0] for r in c.execute(sa.select(bills.c.id).where(bills.c.video_id.in_(old)))]
        if bids:
            c.execute(bill_lines.delete().where(bill_lines.c.bill_id.in_(bids)))
        c.execute(bills.delete().where(bills.c.video_id.in_(old)))
        c.execute(videos.delete().where(videos.c.id.in_(old)))
        return len(old)
