"""FastAPI application: REST + WebSocket.

    python -m server.serve                 # http://127.0.0.1:8000, OpenAPI docs at /docs
    python -m server.live                  # API + staff app + simulated cameras and shoppers

Route groups (tags in the OpenAPI spec):
    auth        staff login (PIN) -> bearer token
    incidents   ingestion (edge webhook), list/filter, detail, clip, resolve, link
    pos         check-flag interlock, checkout, manual lock / override, terminals
    edge        signed endpoints for edge workers: heartbeat, frames, check-in, cart events, clip upload
    cameras     live MJPEG stream from the Redis frame buffer, snapshots
    system      health, stats, store configuration, plain-language search
    realtime    WebSocket /ws/alerts (Redis pub/sub fan-out)
"""
import asyncio
import json
import logging
import os
import shutil
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Literal

import sqlalchemy as sa
from fastapi import (Body, Depends, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session, selectinload

from nlp.incidents import LANGS, search as nl_search

from . import db as dbm
from . import faces
from . import services as svc
from .bus import ALERTS, Bus
from .config import get_settings
from .models import (BEHAVIORS, DEFAULT_SETTINGS, AuditLog, Camera, ClipBlob, CartItem, Customer, EdgeNode, FaceProfile,
                     IncidentClip, PosLock, PosTerminal, PosTransaction, Product, SecurityIncident, StoreSetting, User, utcnow)
from .security import Staff, check_pin, current_staff, make_token, read_token, require, verify_edge

log = logging.getLogger("retailguard")
LANG_RE = "^(" + "|".join(LANGS) + ")$"


# ---------------------------------------------------------------- request bodies
class LoginIn(BaseModel):
    username: str = Field(max_length=40, examples=["supervisor"])
    pin: str = Field(max_length=32, examples=["2222"])


class IncidentIn(BaseModel):
    """Webhook payload sent by the edge worker the moment a behaviour is detected.
    The 10 s clip follows ~5 s later (PUT /api/edge/incidents/{event_uid}/clip)."""
    event_uid: str = Field(min_length=8, max_length=64, description="unique per event; retries are idempotent")
    camera_code: str = Field(examples=["CAM-F1-APPAREL"])
    behavior_type: Literal["CONCEALMENT", "DAMAGE"]
    confidence: float = Field(ge=0, le=1)
    event_ts: float = Field(description="UNIX time of the detection (seconds)")
    track_id: int | None = Field(None, description="temporary per-visit track id (no face, no identity)")
    customer_code: str | None = Field(None, max_length=40, description="pass code if the edge already knows it")
    pre_event_s: float = 5.0
    post_event_s: float = 5.0
    model_name: str | None = Field(None, examples=["yolov8n-pose + st-gcn v1"])
    details: dict | None = Field(None, description="window scores, keypoint summary, etc.")


class ResolveIn(BaseModel):
    action: Literal["clear", "surrendered", "paid", "escalate"] = Field(
        description="clear = false alarm; surrendered = item handed back; paid = customer pays; escalate = keep hold")
    note: str = Field("", max_length=500)


class LinkIn(BaseModel):
    customer_code: str = Field(min_length=2, max_length=40)


class CheckFlagIn(BaseModel):
    terminal_code: str = Field(examples=["POS-1"])
    customer_code: str = Field(min_length=2, max_length=40, examples=["C-1003"])


class Line(BaseModel):
    sku: str
    qty: int = Field(1, ge=1, le=99)


class CheckoutIn(BaseModel):
    terminal_code: str
    customer_code: str
    lines: list[Line]
    returned_item_ids: list[int] = Field(default_factory=list, description="cart items the customer chose to leave")
    accept_missing: bool = Field(False, description="bill anyway; logs an UNSCANNED incident for review")


class OverrideIn(BaseModel):
    reason: str = Field(min_length=3, max_length=300)


class CheckinIn(BaseModel):
    customer_code: str
    camera_code: str | None = None
    track_id: int | None = None


class CartEventIn(BaseModel):
    action: Literal["pick", "putback"]
    customer_code: str | None = None
    track_id: int | None = None
    sku: str | None = None
    label: str | None = None
    camera_code: str | None = None


class HeartbeatIn(BaseModel):
    node: str
    version: str | None = None
    model_info: dict | None = None
    cameras: dict[str, dict] = Field(default_factory=dict, description="camera_code -> {fps, latency_ms, status}")
    stats: dict | None = None


class CameraIn(BaseModel):
    code: str | None = Field(None, max_length=30)
    name: str | None = Field(None, max_length=80)
    floor: str | None = Field(None, max_length=20)
    section: str | None = Field(None, max_length=60)
    stream_url: str | None = Field(None, max_length=300)
    is_entry: bool | None = None


class SettingsIn(BaseModel):
    values: dict = Field(description="subset of store settings to change, e.g. {'threshold.DAMAGE': 0.8}")


SETTING_RULES = {
    "threshold.CONCEALMENT": (float, 0.3, 0.99), "threshold.DAMAGE": (float, 0.3, 0.99),
    "buffer.pre_s": (float, 1, 15), "buffer.post_s": (float, 1, 15), "cooldown_s": (float, 5, 600),
    "window_frames": (int, 10, 90), "clip_retention_days": (int, 1, 365),
    "face.enabled": (int, 0, 1), "face.signage_confirmed": (int, 0, 1), "face.match_threshold": (float, 0.2, 0.9),
    "face.retention_days": (int, 1, 365), "face.watch_retention_days": (int, 1, 730), "face.watch_alerts": (int, 0, 1),
}


class FaceIn(BaseModel):
    camera_code: str | None = Field(None, max_length=30)
    track_id: int | None = None
    embedding: str = Field(max_length=8000, description="base64 float32 face embedding (128 values for SFace)")
    model: str = Field("sface", max_length=40)
    quality: float | None = None


class WatchIn(BaseModel):
    watch: bool
    reason: str | None = Field(None, max_length=500)


class EraseIn(BaseModel):
    reason: str = Field(min_length=3, max_length=500, description="e.g. 'customer asked at the counter'")


# ---------------------------------------------------------------- app factory
def create_app(bus: Bus = None) -> FastAPI:
    cfg = get_settings()
    dbm.engine()
    dbm.init_schema()
    bus = bus or Bus.connect(cfg.redis_url)
    if cfg.seed_demo:
        from .seed import seed
        with dbm.session_scope() as s:
            seed(s)
    with dbm.session_scope() as s:
        n = svc.warm_flags(s, bus)
        log.info("flag cache warmed: %d flagged customers", n)

    ws_clients = set()

    @asynccontextmanager
    async def lifespan(app):
        task = asyncio.create_task(_camera_watchdog())
        yield
        task.cancel()

    async def _camera_watchdog():
        """Marks cameras OFFLINE when no heartbeat for 15 s (System Health)."""
        while True:
            await asyncio.sleep(5)
            try:
                await asyncio.to_thread(_mark_offline)
            except Exception as e:      # pragma: no cover
                log.warning("watchdog: %s", e)

    last_face_purge = [0.0]

    def _mark_offline():
        if time.time() - last_face_purge[0] > 600:          # face retention, every 10 minutes
            last_face_purge[0] = time.time()
            with dbm.session_scope() as s:
                n = faces.purge(s)
                if n:
                    log.info("face retention: %d visitor profiles deleted", n)
        with dbm.session_scope() as s:
            cut = utcnow() - timedelta(seconds=15)
            for c in s.scalars(sa.select(Camera).where(Camera.status != "OFFLINE")):
                if not c.last_heartbeat_at or c.last_heartbeat_at < cut:
                    c.status = "OFFLINE"
                    bus.publish("camera.status", {"code": c.code, "status": "OFFLINE"})

    app = FastAPI(
        title="Retail Guard: Smart Retail Security & POS Interlock API", version="2.0.0", lifespan=lifespan,
        description="Edge CV incidents, POS billing holds pending staff review, live alerts. "
                    "The system flags; a person decides. No face images are stored; face recognition (off "
                    "until the consent notice is confirmed) keeps only encrypted embeddings under visitor codes.",
        openapi_tags=[{"name": n} for n in ("auth", "incidents", "pos", "edge", "cameras", "faces", "system")])
    app.state.bus = bus
    app.add_middleware(CORSMiddleware, allow_origins=[o for o in cfg.cors_origins.split(",") if o],
                       allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def timing(request: Request, call_next):
        t = time.perf_counter()
        resp = await call_next(request)
        resp.headers["X-Response-Time-ms"] = f"{(time.perf_counter() - t) * 1000:.1f}"
        return resp

    get_db = dbm.get_db

    # ============================================================ auth
    failures: dict = {}          # (client ip, username) -> recent failed attempt times

    def _client_ip(request: Request):
        fwd = request.headers.get("x-forwarded-for", "")
        return fwd.split(",")[0].strip() or (request.client.host if request.client else "?")

    @app.post("/api/auth/login", tags=["auth"], summary="Staff login with username + PIN -> bearer token",
              description="5 wrong PINs for one username from one address within 10 minutes block further "
                          "attempts for 10 minutes (429).")
    def login(body: LoginIn, request: Request, db: Session = Depends(get_db)):
        key = (_client_ip(request), body.username.strip().lower())
        now = time.time()
        recent = [t for t in failures.get(key, []) if now - t < 600]
        if len(recent) >= 5:
            raise HTTPException(429, "too many wrong PINs: try again in a few minutes")
        u = db.scalar(sa.select(User).where(User.username == body.username.strip().lower(), User.is_active.is_(True)))
        if not u or not check_pin(body.pin, u.pin_hash):
            failures[key] = recent + [now]
            if len(failures) > 10_000:
                failures.clear()
            raise HTTPException(401, "wrong username or PIN")
        failures.pop(key, None)
        u.last_login_at = utcnow()
        svc.audit(db, u.username, "auth.login", "user", u.id, actor_id=u.id)
        return {"token": make_token(u.id, u.username, u.role), "user": {
            "id": u.id, "username": u.username, "display_name": u.display_name, "role": u.role}}

    @app.get("/api/auth/me", tags=["auth"], summary="Who am I (token check)")
    def me(staff: Staff = Depends(current_staff)):
        return {"id": staff.id, "username": staff.username, "role": staff.role}

    # ============================================================ incidents
    @app.post("/api/incidents", tags=["incidents", "edge"], status_code=201,
              summary="Incident ingestion webhook (edge worker, HMAC signed)")
    def ingest(body: IncidentIn, response: Response, node: str = Depends(verify_edge), db: Session = Depends(get_db)):
        inc, created = svc.ingest_incident(db, bus, body.model_dump(), node)
        if not created:
            response.status_code = 200
        return {"id": inc.id, "created": created, "status": inc.status,
                "customer_code": inc.customer.external_code if inc.customer else None,
                "clip_upload": f"/api/edge/incidents/{inc.event_uid}/clip"}

    def _inc_query():
        return sa.select(SecurityIncident).options(selectinload(SecurityIncident.clips),
                                                   selectinload(SecurityIncident.camera),
                                                   selectinload(SecurityIncident.customer))

    @app.get("/api/incidents", tags=["incidents"], summary="List / filter incidents (Incident History)")
    def list_incidents(status: str | None = Query(None, description="OPEN, RESOLVED, ESCALATED (comma list)"),
                       behavior: str | None = Query(None, description="CONCEALMENT, DAMAGE, UNSCANNED, MANUAL"),
                       floor: str | None = None, section: str | None = None, camera: str | None = None,
                       customer: str | None = None, severity: str | None = None,
                       since: datetime | None = None, until: datetime | None = None,
                       ids: str | None = Query(None, description="comma list of ids (from /api/search)"),
                       lang: str = Query("en", pattern=LANG_RE), limit: int = Query(100, ge=1, le=500),
                       offset: int = Query(0, ge=0), staff: Staff = Depends(current_staff),
                       db: Session = Depends(get_db)):
        q = _inc_query().outerjoin(Camera, SecurityIncident.camera_id == Camera.id) \
            .outerjoin(Customer, SecurityIncident.customer_id == Customer.id)
        cnt = sa.select(sa.func.count(SecurityIncident.id)).outerjoin(Camera, SecurityIncident.camera_id == Camera.id) \
            .outerjoin(Customer, SecurityIncident.customer_id == Customer.id)
        conds = []
        if status:
            conds.append(SecurityIncident.status.in_([s.strip().upper() for s in status.split(",")]))
        if behavior:
            conds.append(SecurityIncident.behavior_type.in_([s.strip().upper() for s in behavior.split(",")]))
        if severity:
            conds.append(SecurityIncident.severity == severity.upper())
        if floor:
            conds.append(Camera.floor == floor)
        if section:
            conds.append(Camera.section == section)
        if camera:
            conds.append(Camera.code == camera)
        if customer:
            conds.append(Customer.external_code == customer.strip().upper())
        if since:
            conds.append(SecurityIncident.event_at >= since)
        if until:
            conds.append(SecurityIncident.event_at < until)
        if ids is not None:
            conds.append(SecurityIncident.id.in_([int(x) for x in ids.split(",") if x.strip().isdigit()]))
        if conds:
            q, cnt = q.where(*conds), cnt.where(*conds)
        rows = db.scalars(q.order_by(SecurityIncident.event_at.desc()).limit(limit).offset(offset)).all()
        return {"total": db.scalar(cnt), "incidents": [svc.incident_dict(i, lang) for i in rows]}

    def _load(db, incident_id):
        i = db.scalar(_inc_query().where(SecurityIncident.id == incident_id))
        if not i:
            raise HTTPException(404, f"no incident {incident_id}")
        return i

    @app.get("/api/incidents/{incident_id}", tags=["incidents"], summary="One incident: alert texts (en/hi/hinglish), clip metadata, locks, cart, audit trail")
    def get_incident(incident_id: int, lang: str = Query("en", pattern=LANG_RE), staff: Staff = Depends(current_staff),
                     db: Session = Depends(get_db)):
        return svc.incident_dict(_load(db, incident_id), lang, full=True, db=db)

    @app.get("/api/incidents/{incident_id}/clip", tags=["incidents"], summary="10 s evidence clip (heads blurred)")
    def get_clip(incident_id: int, staff: Staff = Depends(current_staff), db: Session = Depends(get_db)):
        i = _load(db, incident_id)
        c = next((c for c in reversed(i.clips) if c.status == "READY"), None)
        if not c:
            raise HTTPException(404, "clip not uploaded yet")
        if c.storage_path.startswith("db:"):
            blob = db.get(ClipBlob, c.id)
            if not blob:
                raise HTTPException(404, "clip data missing")
            svc.audit(db, staff.username, "clip.viewed", "incident", i.id, actor_id=staff.id)
            return Response(blob.data, media_type=c.mime_type or "video/mp4",
                            headers={"Cache-Control": "private, max-age=600", "Accept-Ranges": "none"})
        p = (cfg.media_dir / c.storage_path).resolve()
        if not p.is_file() or cfg.media_dir.resolve() not in p.parents:
            raise HTTPException(404, "clip file missing")
        svc.audit(db, staff.username, "clip.viewed", "incident", i.id, actor_id=staff.id)
        return FileResponse(p, media_type=c.mime_type or "video/mp4", headers={"Cache-Control": "private, max-age=600"})

    @app.post("/api/incidents/{incident_id}/resolve", tags=["incidents"],
              summary="Staff decision: clear / surrendered / paid / escalate (releases the POS hold when nothing is left open)")
    def resolve(incident_id: int, body: ResolveIn, staff: Staff = Depends(require("SUPERVISOR")),
                db: Session = Depends(get_db)):
        inc, released = svc.resolve_incident(db, bus, incident_id, body.action, staff, body.note)
        return {"incident": svc.incident_dict(_load(db, inc.id)), "released_locks": released}

    @app.post("/api/incidents/{incident_id}/link", tags=["incidents"],
              summary="Link an incident to a customer pass code (when the camera track was not linked)")
    def link(incident_id: int, body: LinkIn, staff: Staff = Depends(require("SUPERVISOR")),
             db: Session = Depends(get_db)):
        inc = svc.link_customer(db, bus, incident_id, body.customer_code, staff)
        return svc.incident_dict(_load(db, inc.id))

    # ============================================================ POS
    @app.post("/api/pos/check-flag", tags=["pos"],
              summary="Pre-billing interlock: called when the customer's pass is scanned at the till")
    def check_flag(body: CheckFlagIn, staff: Staff = Depends(require("CASHIER")), db: Session = Depends(get_db)):
        t = time.perf_counter()
        out = svc.check_flag(db, bus, body.terminal_code, body.customer_code, staff)
        out["latency_ms"] = round((time.perf_counter() - t) * 1000, 2)
        return out

    @app.post("/api/pos/checkout", tags=["pos"], summary="Bill the scanned lines (refused with 423 while locked)")
    def checkout(body: CheckoutIn, staff: Staff = Depends(require("CASHIER")), db: Session = Depends(get_db)):
        return svc.checkout(db, bus, body.terminal_code, body.customer_code, [l.model_dump() for l in body.lines],
                            staff, body.returned_item_ids, body.accept_missing)

    @app.get("/api/pos/terminals", tags=["pos"], summary="All terminals with state and active hold")
    def terminals(staff: Staff = Depends(current_staff), db: Session = Depends(get_db)):
        return [svc.terminal_dict(t, db) for t in db.scalars(sa.select(PosTerminal).order_by(PosTerminal.code))]

    @app.get("/api/pos/terminals/{code}", tags=["pos"], summary="One terminal")
    def terminal(code: str, staff: Staff = Depends(current_staff), db: Session = Depends(get_db)):
        return svc.terminal_dict(svc.terminal_by_code(db, code), db)

    @app.post("/api/pos/terminals/{code}/override", tags=["pos"],
              summary="Manual override: release the hold on this terminal (incident stays open for review)")
    def override(code: str, body: OverrideIn, staff: Staff = Depends(require("SUPERVISOR")),
                 db: Session = Depends(get_db)):
        svc.override_terminal(db, bus, code, staff, body.reason)
        return svc.terminal_dict(svc.terminal_by_code(db, code), db)

    @app.post("/api/pos/terminals/{code}/lock", tags=["pos"], summary="Manual hold on a terminal")
    def lock(code: str, body: OverrideIn, staff: Staff = Depends(require("SUPERVISOR")), db: Session = Depends(get_db)):
        svc.manual_lock(db, bus, code, staff, body.reason)
        return svc.terminal_dict(svc.terminal_by_code(db, code), db)

    @app.get("/api/pos/products", tags=["pos"], summary="Product catalogue (SKU, name, price)")
    def products(staff: Staff = Depends(current_staff), db: Session = Depends(get_db)):
        return [{"sku": p.sku, "name": p.name, "category": p.category, "price": float(p.price)}
                for p in db.scalars(sa.select(Product).order_by(Product.category, Product.name))]

    @app.get("/api/pos/cart/{customer_code}", tags=["pos"], summary="Virtual cart the cameras built for a customer")
    def cart(customer_code: str, staff: Staff = Depends(current_staff), db: Session = Depends(get_db)):
        c = svc.customer_by_code(db, customer_code, create=False)
        return svc.cart_for(db, c) if c else []

    # ============================================================ edge (signed)
    @app.post("/api/edge/heartbeat", tags=["edge"], summary="Edge heartbeat: camera FPS/latency in, store settings out")
    def heartbeat(body: HeartbeatIn, node: str = Depends(verify_edge), db: Session = Depends(get_db)):
        st = svc.store(db)
        n = db.scalar(sa.select(EdgeNode).where(EdgeNode.name == body.node))
        if not n:
            n = EdgeNode(store_id=st.id, name=body.node)
            db.add(n)
        n.version, n.model_info, n.stats, n.last_heartbeat_at = body.version, body.model_info, body.stats, utcnow()
        db.flush()
        bus.set_edge_hb(body.node, {"stats": body.stats, "at": time.time()})
        for code, cs in body.cameras.items():
            c = db.scalar(sa.select(Camera).where(Camera.code == code))
            if not c:
                continue
            new = cs.get("status", "ONLINE")
            if c.status != new:
                bus.publish("camera.status", {"code": code, "status": new})
            c.status, c.last_heartbeat_at, c.edge_node_id = new, utcnow(), n.id
            bus.set_camstat(code, cs)
        return {"settings": svc.settings(db, st.id), "settings_version": svc.settings_version(db, st.id),
                "cameras": [{"code": c.code, "stream_url": c.stream_url, "is_entry": c.is_entry}
                            for c in db.scalars(sa.select(Camera).where(Camera.edge_node_id == n.id))]}

    @app.post("/api/edge/frames/{camera_code}", tags=["edge"], status_code=204,
              summary="Push one JPEG frame into the camera's Redis frame buffer")
    async def push_frame(camera_code: str, request: Request, node: str = Depends(verify_edge)):
        data = await request.body()
        if len(data) > 2_000_000:
            raise HTTPException(413, "frame too large")
        scene = request.headers.get("x-edge-meta") or ""     # boxes + keypoints (signed with the frame)
        if len(scene) > 64_000:
            scene = ""
        await asyncio.to_thread(bus.push_frame, camera_code, data, time.time(), cfg.frame_stream_len, scene)
        return Response(status_code=204)

    @app.post("/api/edge/checkin", tags=["edge"], summary="Pass scanned at the entry: bind track id to customer code")
    def edge_checkin(body: CheckinIn, node: str = Depends(verify_edge), db: Session = Depends(get_db)):
        s = svc.checkin(db, bus, body.customer_code, body.camera_code, body.track_id)
        return {"session_id": s.id}

    @app.post("/api/edge/faces", tags=["edge", "faces"],
              summary="Face embedding of one person track (no image): match or create a visitor profile")
    def edge_face(body: FaceIn, node: str = Depends(verify_edge), db: Session = Depends(get_db)):
        return faces.observe(db, bus, body.camera_code, body.track_id, body.embedding, body.model, body.quality)

    @app.post("/api/edge/cart-events", tags=["edge"], summary="Camera saw a pick / put-back")
    def edge_cart(body: CartEventIn, node: str = Depends(verify_edge), db: Session = Depends(get_db)):
        it = svc.cart_event(db, bus, body.action, body.customer_code, body.track_id, body.sku, body.label,
                            body.camera_code)
        return {"ok": it is not None, "item": svc.cart_dict(it) if it else None}

    @app.put("/api/edge/incidents/{event_uid}/clip", tags=["edge"],
             summary="Upload the 10 s clip (body = video bytes, X-Edge-Meta = JSON video metadata)")
    async def upload_clip(event_uid: str, request: Request, node: str = Depends(verify_edge)):
        data = await request.body()
        if len(data) > 50_000_000:
            raise HTTPException(413, "clip too large")
        meta = json.loads(request.headers.get("x-edge-meta") or "{}")

        def work():
            with dbm.session_scope() as s:
                return svc.clip_dict(svc.attach_clip(s, bus, event_uid, data, meta, cfg.media_dir, node))
        return await asyncio.to_thread(work)

    # ============================================================ cameras (live view)
    @app.get("/api/cameras", tags=["cameras"], summary="Cameras with live status, FPS, people count, buffered frames")
    def cameras(staff: Staff = Depends(current_staff), db: Session = Depends(get_db)):
        out = []
        for c in db.scalars(sa.select(Camera).order_by(Camera.floor, Camera.code)):
            st = bus.camstat(c.code) or {}
            out.append({"id": c.id, "code": c.code, "name": c.name, "floor": c.floor, "section": c.section,
                        "status": c.status, "is_entry": c.is_entry, "stream_url": c.stream_url,
                        "last_heartbeat_at": svc.iso(c.last_heartbeat_at), "fps": st.get("fps"),
                        "latency_ms": st.get("latency_ms"), "people": st.get("people"),
                        "products": st.get("products"), "bags": st.get("bags"),
                        "buffered_frames": bus.frame_buffer_len(c.code)})
        return out

    @app.get("/api/cameras/{code}/detections", tags=["cameras"],
             summary="Boxes (people, products, bags) and body keypoints of the newest buffered frame")
    def detections(code: str, staff: Staff = Depends(current_staff)):
        ts, sc = bus.latest_scene(code)
        if ts is None:
            raise HTTPException(404, "no frames buffered for this camera")
        return {"camera": code, "frame_ts": ts, "scene": sc}

    @app.get("/api/cameras/{code}/snapshot.jpg", tags=["cameras"], summary="Latest frame from the Redis frame buffer "
             "(or the buffered frame with ?at=<frame_ts> from /detections, so the picture matches the boxes)")
    def snapshot(code: str, at: float = Query(None), staff: Staff = Depends(current_staff)):
        jpg, _ = bus.frame_at(code, at) if at is not None else bus.latest_frame(code)
        if not jpg:
            raise HTTPException(404, "no frames buffered for this camera")
        return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/cameras/{code}/stream.mjpg", tags=["cameras"], summary="Live MJPEG from the Redis frame buffer")
    async def mjpeg(code: str, request: Request, fps: float = Query(8, ge=1, le=25),
                    staff: Staff = Depends(current_staff)):
        async def gen():
            last = None
            while not await request.is_disconnected():
                jpg, ts = await bus.alatest_frame(code)
                if jpg and ts != last:
                    last = ts
                    yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + \
                          b"\r\n\r\n" + jpg + b"\r\n"
                await asyncio.sleep(1 / fps)
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    # ============================================================ system
    @app.get("/api/health", tags=["system"], summary="Liveness (no login)")
    def health(db: Session = Depends(get_db)):
        db.execute(sa.text("SELECT 1"))
        return {"ok": True, "database": db.bind.dialect.name, "redis": bus.mode}

    @app.get("/api/system/health", tags=["system"], summary="Everything the System Health page shows")
    def system_health(staff: Staff = Depends(current_staff), db: Session = Depends(get_db)):
        t = time.perf_counter()
        db.execute(sa.text("SELECT 1"))
        db_ms = (time.perf_counter() - t) * 1000
        try:
            redis_ms, redis_ok = bus.ping(), True
        except Exception:
            redis_ms, redis_ok = None, False
        nodes = []
        for n in db.scalars(sa.select(EdgeNode).order_by(EdgeNode.name)):
            age = (utcnow() - n.last_heartbeat_at).total_seconds() if n.last_heartbeat_at else None
            nodes.append({"name": n.name, "version": n.version, "model_info": n.model_info, "stats": n.stats,
                          "last_heartbeat_at": svc.iso(n.last_heartbeat_at), "age_s": round(age, 1) if age else None,
                          "online": age is not None and age < 15})
        media = cfg.media_dir
        media.mkdir(parents=True, exist_ok=True)
        used = sum(f.stat().st_size for f in media.rglob("*") if f.is_file())
        du = shutil.disk_usage(media)
        clips = db.execute(sa.select(sa.func.count(), sa.func.coalesce(sa.func.sum(IncidentClip.size_bytes), 0))
                           .where(IncidentClip.status == "READY")).one()
        return {"database": {"ok": True, "dialect": db.bind.dialect.name, "latency_ms": round(db_ms, 2)},
                "redis": {"ok": redis_ok, "mode": bus.mode, "latency_ms": round(redis_ms, 2) if redis_ms else None,
                          "memory_mb": bus.memory_mb()},
                "websocket_clients": len(ws_clients), "edge_nodes": nodes,
                "storage": {"media_dir": str(media), "clips": clips[0], "clips_mb": round(float(clips[1]) / 1e6, 2),
                            "media_used_mb": round(used / 1e6, 2), "disk_free_gb": round(du.free / 1e9, 1),
                            "disk_total_gb": round(du.total / 1e9, 1)},
                "server_time": svc.iso(utcnow())}

    @app.get("/api/stats", tags=["system"], summary="Counters for the Live Command header")
    def stats(staff: Staff = Depends(current_staff), db: Session = Depends(get_db)):
        start = datetime.now(timezone.utc) - timedelta(hours=24)
        by = db.execute(sa.select(SecurityIncident.status, SecurityIncident.behavior_type, sa.func.count())
                        .where(SecurityIncident.event_at >= start)
                        .group_by(SecurityIncident.status, SecurityIncident.behavior_type)).all()
        out = {"last_24h": {"total": 0, "OPEN": 0, "RESOLVED": 0, "ESCALATED": 0, **{b: 0 for b in BEHAVIORS}}}
        for status, b, n in by:
            out["last_24h"]["total"] += n
            out["last_24h"][status] += n
            out["last_24h"][b] += n
        out["open_now"] = db.scalar(sa.select(sa.func.count()).where(SecurityIncident.status.in_(("OPEN", "ESCALATED"))))
        out["active_locks"] = db.scalar(sa.select(sa.func.count()).where(PosLock.is_locked.is_(True)))
        out["false_positive_rate"] = None
        res = db.execute(sa.select(SecurityIncident.resolution, sa.func.count()).where(
            SecurityIncident.status == "RESOLVED", SecurityIncident.behavior_type.in_(("CONCEALMENT", "DAMAGE")))
            .group_by(SecurityIncident.resolution)).all()
        tot = sum(n for _, n in res)
        if tot:
            out["false_positive_rate"] = round(sum(n for r, n in res if r == "FALSE_POSITIVE") / tot, 3)
        out["cameras_online"] = db.scalar(sa.select(sa.func.count()).where(Camera.status == "ONLINE"))
        out["cameras_total"] = db.scalar(sa.select(sa.func.count()).select_from(Camera))
        return out

    @app.get("/api/search", tags=["system"], summary="Plain-language incident search (NLP)")
    def search(q: str = Query(..., min_length=2, max_length=300), staff: Staff = Depends(current_staff),
               db: Session = Depends(get_db)):
        return nl_search(db, q)

    @app.get("/api/audit", tags=["system"], summary="Audit log (who did what, when)")
    def audit_log(limit: int = Query(100, le=500), staff: Staff = Depends(require("SUPERVISOR")),
                  db: Session = Depends(get_db)):
        return [{"at": svc.iso(a.at), "actor": a.actor, "action": a.action, "entity": a.entity,
                 "entity_id": a.entity_id, "details": a.details}
                for a in db.scalars(sa.select(AuditLog).order_by(AuditLog.id.desc()).limit(limit))]

    # ------------------------------------------------------------ face recognition (visitors)
    @app.get("/api/faces", tags=["faces"], summary="Recognised visitors (SUPERVISOR+): pseudonymous codes, no images")
    def list_faces(watch: bool | None = Query(None), q: str | None = Query(None, max_length=40),
                   limit: int = Query(100, ge=1, le=500), staff: Staff = Depends(require("SUPERVISOR")),
                   db: Session = Depends(get_db)):
        st = svc.store(db)
        cfg_s = svc.settings(db, st.id)
        qy = sa.select(FaceProfile)
        if watch is not None:
            qy = qy.where(FaceProfile.watch.is_(watch))
        if q:
            qy = qy.outerjoin(Customer, Customer.id == FaceProfile.customer_id).where(sa.or_(
                FaceProfile.visitor_code.ilike(f"%{q}%"), Customer.external_code.ilike(f"%{q}%")))
        total = db.scalar(sa.select(sa.func.count()).select_from(qy.subquery()))
        rows = db.scalars(qy.order_by(FaceProfile.last_seen_at.desc()).limit(limit))
        today = utcnow() - timedelta(hours=24)
        return {"enabled": faces.enabled(cfg_s), "total": total,
                "watchlist": db.scalar(sa.select(sa.func.count(FaceProfile.id)).where(FaceProfile.watch.is_(True))),
                "seen_24h": db.scalar(sa.select(sa.func.count(FaceProfile.id)).where(FaceProfile.last_seen_at >= today)),
                "retention_days": cfg_s["face.retention_days"],
                "watch_seen": faces.recent_watch(db),
                "visitors": [faces.profile_dict(p, db) for p in rows]}

    @app.get("/api/faces/{code}", tags=["faces"], summary="One visitor: visits, cameras, incidents (viewing is audited)")
    def get_face(code: str, staff: Staff = Depends(require("SUPERVISOR")), db: Session = Depends(get_db)):
        p = faces.by_code(db, code)
        svc.audit(db, staff.username, "face.view", "face_profile", code, None, actor_id=staff.id)
        return faces.profile_dict(p, db, full=True)

    @app.post("/api/faces/{code}/watch", tags=["faces"],
              summary="Put a visitor on / off the watchlist (reason required). A match only alerts staff.")
    def watch_face(code: str, body: WatchIn, staff: Staff = Depends(require("SUPERVISOR")), db: Session = Depends(get_db)):
        return faces.profile_dict(faces.set_watch(db, code, body.watch, body.reason, staff), db)

    @app.post("/api/faces/{code}/erase", tags=["faces"], summary="Delete a visitor's face profile now (right to erasure)")
    def erase_face(code: str, body: EraseIn, staff: Staff = Depends(require("SUPERVISOR")), db: Session = Depends(get_db)):
        faces.erase(db, code, body.reason, staff)
        return {"erased": code}

    @app.post("/api/faces/erase-all", tags=["faces"], summary="Delete every face profile (ADMIN)")
    def erase_all_faces(body: EraseIn, staff: Staff = Depends(require("ADMIN")), db: Session = Depends(get_db)):
        return {"erased": faces.erase_all(db, staff, body.reason)}

    # ------------------------------------------------------------ store configuration
    @app.get("/api/config", tags=["system"], summary="Store, cameras, terminals and tunable settings")
    def get_config(staff: Staff = Depends(current_staff), db: Session = Depends(get_db)):
        st = svc.store(db)
        return {"store": {"id": st.id, "code": st.code, "name": st.name, "city": st.city, "timezone": st.timezone},
                "settings": svc.settings(db, st.id), "defaults": DEFAULT_SETTINGS,
                "settings_version": svc.settings_version(db, st.id),
                "cameras": [{"id": c.id, "code": c.code, "name": c.name, "floor": c.floor, "section": c.section,
                             "stream_url": c.stream_url, "is_entry": c.is_entry, "status": c.status}
                            for c in db.scalars(sa.select(Camera).order_by(Camera.floor, Camera.code))],
                "terminals": [{"code": t.code, "name": t.name} for t in db.scalars(sa.select(PosTerminal))],
                "privacy": {"customer_pii_allowed": cfg.allow_customer_pii, "face_images_stored": False,
                            "face_recognition": faces.enabled(svc.settings(db, st.id)),
                            "face_key_set": bool(os.environ.get("FACE_KEY")),
                            "lock_policy": "hold pending staff review"}}

    @app.put("/api/config/settings", tags=["system"], summary="Change thresholds / buffer / cooldown / lock policy (ADMIN)")
    def put_settings(body: SettingsIn, staff: Staff = Depends(require("ADMIN")), db: Session = Depends(get_db)):
        st = svc.store(db)
        for k, v in body.values.items():
            if k in SETTING_RULES:
                typ, lo, hi = SETTING_RULES[k]
                try:
                    v = typ(v)
                except (TypeError, ValueError):
                    raise HTTPException(422, f"{k} must be a number")
                if not lo <= v <= hi:
                    raise HTTPException(422, f"{k} must be between {lo} and {hi}")
            elif k == "lock_on":
                if not isinstance(v, list) or not set(v) <= {"CONCEALMENT", "DAMAGE"}:
                    raise HTTPException(422, "lock_on must be a subset of ['CONCEALMENT', 'DAMAGE']")
            else:
                raise HTTPException(422, f"unknown setting {k}")
            if k == "face.enabled" and v == 1:
                signage = body.values.get("face.signage_confirmed", svc.settings(db, st.id)["face.signage_confirmed"])
                if not int(signage):
                    raise HTTPException(422, "Face recognition needs the consent notice first: put up the signage "
                                             "at the entrance and confirm it (face.signage_confirmed = 1).")
            row = db.get(StoreSetting, (st.id, k))
            if row:
                row.value, row.updated_by, row.updated_at = v, staff.id, utcnow()
            else:
                db.add(StoreSetting(store_id=st.id, key=k, value=v, updated_by=staff.id))
        svc.audit(db, staff.username, "config.settings", "store", st.id, body.values, actor_id=staff.id)
        db.flush()
        bus.publish("config.updated", {"settings_version": svc.settings_version(db, st.id)})
        return svc.settings(db, st.id)

    @app.post("/api/config/cameras", tags=["system"], status_code=201, summary="Add a camera")
    def add_camera(body: CameraIn, staff: Staff = Depends(require("ADMIN")), db: Session = Depends(get_db)):
        if not (body.code and body.name and body.floor and body.section):
            raise HTTPException(422, "code, name, floor and section are needed")
        if db.scalar(sa.select(Camera).where(Camera.code == body.code)):
            raise HTTPException(409, "camera code exists")
        c = Camera(store_id=svc.store(db).id, **{k: v for k, v in body.model_dump().items() if v is not None})
        db.add(c)
        db.flush()
        svc.audit(db, staff.username, "config.camera_added", "camera", c.code, body.model_dump(), actor_id=staff.id)
        return {"id": c.id, "code": c.code}

    @app.patch("/api/config/cameras/{camera_id}", tags=["system"], summary="Edit camera name / floor / section / stream / entry flag")
    def patch_camera(camera_id: int, body: CameraIn, staff: Staff = Depends(require("ADMIN")),
                     db: Session = Depends(get_db)):
        c = db.get(Camera, camera_id)
        if not c:
            raise HTTPException(404, "no such camera")
        ch = {k: v for k, v in body.model_dump().items() if v is not None and k != "code"}
        for k, v in ch.items():
            setattr(c, k, v)
        svc.audit(db, staff.username, "config.camera_changed", "camera", c.code, ch, actor_id=staff.id)
        return {"id": c.id, "code": c.code, **ch}

    # ============================================================ realtime
    @app.websocket("/ws/alerts")
    async def ws_alerts(ws: WebSocket, token: str = Query(...)):
        """Every event (incident.created, incident.updated, incident.clip_ready, pos.locked,
        pos.unlocked, pos.checkout, cart.updated, camera.status, config.updated) as
        {"event": ..., "data": ..., "ts": ...}. Fed by Redis pub/sub so it scales to
        several API workers."""
        if not read_token(token):
            await ws.close(code=4401)
            return
        await ws.accept()
        ws_clients.add(ws)
        ps = bus.ar.pubsub()
        await ps.subscribe(ALERTS)
        await ws.send_json({"event": "hello", "data": {"server_time": time.time()}})

        async def pump():
            while True:
                m = await ps.get_message(ignore_subscribe_messages=True, timeout=1.0)
                if m and m.get("type") == "message":
                    await ws.send_text(m["data"].decode() if isinstance(m["data"], bytes) else m["data"])
                elif m is None:
                    await asyncio.sleep(0.05)

        async def recv():
            while True:
                msg = await ws.receive_text()
                if msg == "ping":
                    await ws.send_json({"event": "pong", "data": {}})

        tasks = [asyncio.create_task(pump()), asyncio.create_task(recv())]
        try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            for t in tasks:
                t.cancel()
            ws_clients.discard(ws)
            try:
                await ps.unsubscribe(ALERTS)
                await ps.aclose()
            except Exception:
                pass

    # ============================================================ the dashboard (static Next.js export)
    if cfg.frontend_dir and (cfg.frontend_dir / "index.html").is_file():
        app.mount("/", StaticFiles(directory=str(cfg.frontend_dir), html=True), name="web")
    else:
        @app.get("/", include_in_schema=False)
        def no_web():
            return JSONResponse({"detail": "web/out not built (cd web && npm install && npm run build). "
                                           "The API works: see /docs."})
    return app
