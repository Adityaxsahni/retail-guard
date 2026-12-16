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


def test_motion_tracks_for_the_3d_view(api):
    """Simulated cameras publish each shopper's motion once; the staff app draws them in 3D from it."""
    import time

    from edge.sim import LEAD_S, MOTION_FPS, SimCamera, SimDirector
    from server.live import add_motion_routes

    cam = SimCamera("CAM-1-ELECTRO", "electronics", seed=1)
    d = SimDirector([cam], seed=3, ambient=False)
    desc = d.scenario("conceal", "C-9")
    add_motion_routes(api.app, d)
    h = login(api)
    assert api.get("/api/cameras/CAM-1-ELECTRO/motion").status_code == 401
    assert api.get("/api/cameras/NOPE/motion", headers=h).status_code == 404
    now = time.time()
    r = api.get(f"/api/cameras/CAM-1-ELECTRO/motion?from={now}&to={now + 60}", headers=h)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["kind"] == "electronics" and abs(body["now"] - now) < 5
    (a,) = body["actors"]
    assert a["id"] == desc["track_id"] and a["t0"] >= now + LEAD_S - 1     # scheduled ahead: no pop-in
    assert len(a["frames"]) >= (a["t1"] - a["t0"]) * MOTION_FPS
    assert all(len(f) == 9 for f in a["frames"])
    assert a["items"] and a["items"][0][3]                                   # the product it picks up
    # samples are the same body the camera worker classifies
    from edge.synth import Body
    act = cam.actors[0]
    i = 40
    st = act.state(act.start + i / MOTION_FPS)
    assert a["frames"][i][:2] == [round(float(st[0][0]), 1), round(float(st[0][1]), 1)]
    assert isinstance(act.body, Body)
    # a caller that already has the samples gets the actor without them
    r = api.get(f"/api/cameras/CAM-1-ELECTRO/motion?from={now}&to={now + 60}&have={a['key']}", headers=h)
    assert "frames" not in r.json()["actors"][0]


def test_journeys_follow_one_shopper_across_every_camera():
    from edge.sim import SimCamera, SimDirector
    from edge.worker import SIM_CAMERAS

    cams = [SimCamera(code, kind, seed=i) for i, (code, kind) in enumerate(SIM_CAMERAS)]
    d = SimDirector(cams, seed=5)
    d.journeys = True
    j = d.journey(1000.0)
    kinds = [d.cams[c].kind for c, _, _ in j["path"]]
    assert kinds[:2] == ["corridor", "entry"] and kinds[-3:] == ["billing", "entry", "corridor"]
    assert 1 <= len(set(kinds) & {"grocery", "dairy", "apparel", "electronics"}) <= 2
    assert all(a[2] <= b[1] for a, b in zip(j["path"], j["path"][1:]))          # one camera at a time
    for code, t0, t1 in j["path"]:                                               # same person id everywhere
        assert any(a.track_id == j["track_id"] and abs(a.start - t0) < 0.01 for a in d.cams[code].actors)
    s = d.scenario("conceal", "C-5", start=2000.0)
    path = d.journey_log[-1]["path"]
    assert d.journey_log[-1]["customer_code"] == "C-5" and d.cams[path[0][0]].kind == "corridor"
    assert s["camera"] in [c for c, _, _ in path]
    assert s["scenario"] == "conceal" and s["expect_alert"]
