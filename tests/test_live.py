"""Store history backfill and the hosted store floor (server/history.py, server/live.py)."""
from datetime import datetime, timedelta, timezone

import sqlalchemy as sa

from conftest import login


def _db():
    from server import db as dbm
    return dbm.session_scope()


def test_history_follows_the_business_rules(api):
    from server.config import get_settings
    from server.history import backfill
    from server.models import AuditLog, IncidentClip, PosLock, PosTransaction, SecurityIncident

    until = datetime(2026, 12, 16, 14, 0, tzinfo=timezone.utc)      # 19:30 in the store
    with _db() as s:
        counts = backfill(s, api.app.state.bus, get_settings().media_dir, days=1, seed=5, until=until)
    assert counts["visits"] > 20 and counts["incidents"] >= 1
    with _db() as s:
        incs = list(s.scalars(sa.select(SecurityIncident)))
        assert incs and all(i.status in ("RESOLVED", "ESCALATED") for i in incs)
        assert all(i.event_at <= until for i in incs)
        assert all(i.event_at >= until - timedelta(days=2) for i in incs)
        camera_incs = [i for i in incs if i.behavior_type != "UNSCANNED"]
        clips = {c.incident_id: c for c in s.scalars(sa.select(IncidentClip))}
        assert all(clips[i.id].status == "READY" and clips[i.id].faces_blurred for i in camera_incs)
        assert not s.scalar(sa.select(sa.func.count()).where(PosLock.is_locked.is_(True)))
        assert s.scalar(sa.select(sa.func.count()).select_from(PosTransaction)) >= counts["visits"]
        # every decision is in the audit log, made by a person (never the system)
        actors = {a.actor for a in s.scalars(sa.select(AuditLog).where(AuditLog.action.like("incident.%"),
                                                                     AuditLog.action != "incident.created"))}
        assert actors and actors <= {"supervisor", "shiftlead"}
    # a second run does nothing
    with _db() as s:
        assert backfill(s, api.app.state.bus, get_settings().media_dir, days=1, until=until) is None
    # the app shows it
    h = login(api)
    r = api.get("/api/incidents?limit=5", headers=h).json()
    assert r["total"] == len(incs)
    assert api.get(f"/api/incidents/{r['incidents'][0]['id']}", headers=h).status_code == 200


def test_store_floor_bills_holds_and_reviews(api):
    from server import services as svc
    from server.live import StoreFloor
    from server.models import PosTransaction, SecurityIncident, utcnow

    bus = api.app.state.bus
    floor = StoreFloor(bus, director=None, seed=1, review_min=10)
    floor.walk_in_visit()
    with _db() as s:
        assert s.scalar(sa.select(sa.func.count()).select_from(PosTransaction)) == 1

    # a customer with an open concealment alert reaches a till: it is held, not billed
    with _db() as s:
        svc.checkin(s, bus, "C-7001", "CAM-G-ENTRY")
        svc.cart_event(s, bus, "pick", customer_code="C-7001", sku="ELE-EARBUDS", camera_code="CAM-1-ELECTRO")
        inc, _ = svc.ingest_incident(s, bus, {
            "event_uid": "t-1", "camera_code": "CAM-1-ELECTRO", "customer_code": "C-7001", "behavior_type": "CONCEALMENT",
            "confidence": 0.95, "event_ts": (utcnow() - timedelta(minutes=30)).timestamp()}, "edge-test")
        inc_id = inc.id
    assert floor.till("C-7001")
    assert floor.held == {"C-7001": floor.held["C-7001"]}
    h = login(api)
    assert any(t["lock"] for t in api.get("/api/pos/terminals", headers=h).json())

    # nobody reviewed it for longer than review_min: the shift lead decides, the hold lifts, the customer pays
    floor.shift_lead_review()
    floor.follow_up_holds()
    with _db() as s:
        i = s.get(SecurityIncident, inc_id)
        assert i.status == "RESOLVED"
        assert s.scalar(sa.select(sa.func.count()).select_from(PosTransaction)) == 2
    assert not floor.held
    assert not any(t["lock"] for t in api.get("/api/pos/terminals", headers=h).json())


def test_clips_can_live_in_the_database(api):
    from server import services as svc
    from server.config import get_settings
    from server.models import utcnow

    cfg = get_settings()
    cfg.clip_store = "db"
    bus = api.app.state.bus
    with _db() as s:
        svc.ingest_incident(s, bus, {"event_uid": "db-1", "camera_code": "CAM-1-ELECTRO", "behavior_type": "DAMAGE",
                                     "confidence": 0.9, "event_ts": utcnow().timestamp()}, "edge-test")
        clip = svc.attach_clip(s, bus, "db-1", b"\x00\x00\x00\x18ftypmp42fake", {"mime_type": "video/mp4"},
                               cfg.media_dir, "edge-test")
        assert clip.storage_path.startswith("db:")
        inc_id = clip.incident_id
    assert not list(cfg.media_dir.rglob("*.mp4")) if cfg.media_dir.exists() else True
    r = api.get(f"/api/incidents/{inc_id}/clip", headers=login(api))
    assert r.status_code == 200 and r.content.endswith(b"fake") and r.headers["content-type"] == "video/mp4"


def test_managed_postgres_urls_get_the_psycopg_driver():
    from server.config import _db_url
    assert _db_url("postgres://u:p@h:5432/d") == "postgresql+psycopg://u:p@h:5432/d"
    assert _db_url("postgresql://u:p@h/d") == "postgresql+psycopg://u:p@h/d"
    assert _db_url("sqlite:///x.db") == "sqlite:///x.db"
