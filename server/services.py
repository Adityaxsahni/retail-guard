"""Business rules, kept out of the HTTP layer so tests and the CLI can call them.

Incident life cycle
    edge webhook -> OPEN (flag set, POS hold if the customer is known)
    staff review of the clip:
        clear        -> RESOLVED / FALSE_POSITIVE   (flag removed, hold released)
        surrendered  -> RESOLVED / ITEM_SURRENDERED (cart item RETURNED, hold released)
        paid         -> RESOLVED / ITEM_PAID        (customer pays for it, hold released)
        escalate     -> ESCALATED                   (hold stays, manager talks to customer)
    ESCALATED can later be resolved the same way.

The program never decides on its own: a hold exists only while an incident
is waiting for a person, and only a person (a `users` row) ends it.
"""
import hashlib
import json
import logging
import uuid
from datetime import datetime, timedelta, timezone

import sqlalchemy as sa
from fastapi import HTTPException
from sqlalchemy.orm import Session, object_session, selectinload

from nlp.incidents import LANGS, incident_text

from .bus import Bus
from .models import (DEFAULT_SETTINGS, AuditLog, Camera, ClipBlob, CartItem, Customer, CustomerSession, IncidentClip,
                     PosLock, PosTerminal, PosTransaction, Product, SecurityIncident, Store, StoreSetting, utcnow)

log = logging.getLogger("retailguard")

OVERRIDE_GRACE = timedelta(minutes=15)   # after a manual override, re-scans of the same customer pass
RESOLVE_ACTIONS = {
    "clear": ("RESOLVED", "FALSE_POSITIVE", "ADMIN_CLEAR"),
    "surrendered": ("RESOLVED", "ITEM_SURRENDERED", "ITEM_SURRENDERED"),
    "paid": ("RESOLVED", "ITEM_PAID", "ITEM_PAID"),
    "escalate": ("ESCALATED", None, None),
}


# ---------------------------------------------------------------- helpers
def iso(dt):
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z") if dt else None


def audit(db: Session, actor, action, entity, entity_id=None, details=None, actor_id=None):
    db.add(AuditLog(actor=actor, actor_id=actor_id, action=action, entity=entity,
                    entity_id=str(entity_id) if entity_id is not None else None, details=details))


def store(db: Session, code=None):
    q = sa.select(Store)
    if code:
        q = q.where(Store.code == code)
    st = db.scalars(q.order_by(Store.id)).first()
    if not st:
        raise HTTPException(500, "no store configured: run `python -m server.seed`")
    return st


def settings(db: Session, store_id):
    out = dict(DEFAULT_SETTINGS)
    for r in db.scalars(sa.select(StoreSetting).where(StoreSetting.store_id == store_id)):
        out[r.key] = r.value
    return out


def settings_version(db: Session, store_id):
    v = db.scalar(sa.select(sa.func.max(StoreSetting.updated_at)).where(StoreSetting.store_id == store_id))
    cams = db.scalar(sa.select(sa.func.count()).select_from(Camera).where(Camera.store_id == store_id))
    return hashlib.sha1(f"{v}|{cams}".encode()).hexdigest()[:10]


def customer_by_code(db: Session, code, create=True):
    code = code.strip().upper()
    c = db.scalar(sa.select(Customer).where(Customer.external_code == code))
    if c is None and create:
        c = Customer(external_code=code)
        db.add(c)
        db.flush()
    return c


def terminal_by_code(db: Session, code):
    t = db.scalar(sa.select(PosTerminal).where(PosTerminal.code == code))
    if not t:
        raise HTTPException(404, f"no POS terminal {code}")
    return t


def camera_by_code(db: Session, code):
    c = db.scalar(sa.select(Camera).where(Camera.code == code))
    if not c:
        raise HTTPException(404, f"unknown camera {code}")
    return c


def severity_for(behavior, conf):
    if behavior == "CONCEALMENT":
        return "HIGH" if conf >= 0.85 else "MEDIUM"
    if behavior == "DAMAGE":
        return "HIGH" if conf >= 0.90 else "MEDIUM"
    if behavior == "UNSCANNED":
        return "LOW"
    return "MEDIUM"


# ---------------------------------------------------------------- flags (Redis + PostgreSQL)
def flag_from_db(db: Session, customer: Customer, lock_on=None):
    """Truth: the customer's OPEN/ESCALATED incidents of a lock-worthy behaviour."""
    lock_on = lock_on or DEFAULT_SETTINGS["lock_on"]
    incs = db.scalars(sa.select(SecurityIncident).where(
        SecurityIncident.customer_id == customer.id, SecurityIncident.status.in_(("OPEN", "ESCALATED")),
        SecurityIncident.behavior_type.in_(lock_on)).order_by(SecurityIncident.event_at)).all()
    if not incs:
        return None
    return {"customer_code": customer.external_code, "incident_ids": [i.id for i in incs],
            "behaviors": sorted({i.behavior_type for i in incs}),
            "status": "ESCALATED" if any(i.status == "ESCALATED" for i in incs) else "OPEN",
            "reason": "; ".join(sorted({BEHAVIOR_REASON[i.behavior_type] for i in incs})),
            "since": iso(incs[0].event_at)}


BEHAVIOR_REASON = {"CONCEALMENT": "possible concealment of merchandise", "DAMAGE": "possible damage to merchandise",
                   "UNSCANNED": "unscanned items", "MANUAL": "flagged by staff"}


def refresh_flag(db: Session, bus: Bus, customer: Customer):
    st = store(db)
    flag = flag_from_db(db, customer, settings(db, st.id)["lock_on"])
    try:
        bus.set_flag(customer.external_code, flag) if flag else bus.clear_flag(customer.external_code)
    except Exception as e:   # Redis down: PostgreSQL still has the truth
        log.warning("flag cache write failed: %s", e)
    return flag


def get_flag(db: Session, bus: Bus, customer: Customer):
    """Fast path: Redis. Fallback: PostgreSQL."""
    try:
        return bus.get_flag(customer.external_code), "redis"
    except Exception as e:
        log.warning("flag cache read failed, using PostgreSQL: %s", e)
        return flag_from_db(db, customer, settings(db, store(db).id)["lock_on"]), "postgres"


def warm_flags(db: Session, bus: Bus):
    """Rebuild the Redis flag cache from PostgreSQL (start-up, or after Redis restarts)."""
    bus.clear_all_flags()
    n = 0
    ids = db.scalars(sa.select(SecurityIncident.customer_id).where(
        SecurityIncident.status.in_(("OPEN", "ESCALATED")), SecurityIncident.customer_id.is_not(None)).distinct()).all()
    for cid in ids:
        if refresh_flag(db, bus, db.get(Customer, cid)):
            n += 1
    return n


# ---------------------------------------------------------------- serializers
def incident_dict(i: SecurityIncident, lang="en", full=False, db: Session = None):
    clip = next((c for c in reversed(i.clips) if c.status != "PURGED"), None) if i.clips else None
    d = {
        "id": i.id, "event_uid": i.event_uid, "behavior_type": i.behavior_type, "confidence": round(i.confidence, 3),
        "severity": i.severity, "status": i.status, "resolution": i.resolution, "event_at": iso(i.event_at),
        "created_at": iso(i.created_at), "resolved_at": iso(i.resolved_at), "track_id": i.track_id,
        "customer_code": i.customer.external_code if i.customer else None,
        "camera": {"id": i.camera.id, "code": i.camera.code, "name": i.camera.name, "floor": i.camera.floor,
                   "section": i.camera.section} if i.camera else None,
        "clip": clip_dict(clip) if clip else None,
        "text": incident_text(i, lang, locked=(i.status != "RESOLVED" and i.customer_id is not None
                                               and i.behavior_type in ("CONCEALMENT", "DAMAGE"))),
        "model_name": i.model_name, "resolution_note": i.resolution_note,
        "visitor_code": None,
    }
    sess = db if db is not None else object_session(i)
    if i.face_profile_id is not None and sess is not None:
        from .models import FaceProfile
        fp = sess.get(FaceProfile, i.face_profile_id)
        if fp is not None:
            d["visitor_code"] = fp.visitor_code
            if full:
                from .faces import profile_dict
                d["visitor"] = profile_dict(fp, sess)
    if full and db is not None:
        d["texts"] = {lg: incident_text(i, lg, locked=d["status"] != "RESOLVED" and i.customer_id is not None)
                      for lg in LANGS}
        d["details"] = i.details or {}
        d["clips"] = [clip_dict(c) for c in i.clips]
        d["locks"] = [lock_dict(lk, db) for lk in db.scalars(sa.select(PosLock).where(PosLock.incident_id == i.id))]
        d["audit"] = [{"at": iso(a.at), "actor": a.actor, "action": a.action, "details": a.details}
                      for a in db.scalars(sa.select(AuditLog).where(AuditLog.entity == "incident",
                                                                    AuditLog.entity_id == str(i.id))
                                          .order_by(AuditLog.at))]
        d["cart"] = [cart_dict(c) for c in db.scalars(sa.select(CartItem).where(
            CartItem.customer_id == i.customer_id).order_by(CartItem.added_at))] if i.customer_id else []
    return d


def clip_dict(c: IncidentClip):
    return {"id": c.id, "status": c.status, "url": f"/api/incidents/{c.incident_id}/clip" if c.status == "READY" else None,
            "mime_type": c.mime_type, "codec": c.codec, "width": c.width, "height": c.height, "fps": c.fps,
            "frame_count": c.frame_count, "duration_s": c.duration_s, "pre_event_s": c.pre_event_s,
            "post_event_s": c.post_event_s, "started_at": iso(c.started_at), "ended_at": iso(c.ended_at),
            "size_bytes": c.size_bytes, "sha256": c.sha256, "faces_blurred": c.faces_blurred}


def lock_dict(lk: PosLock, db: Session):
    t = db.get(PosTerminal, lk.terminal_id)
    c = db.get(Customer, lk.customer_id) if lk.customer_id else None
    return {"id": lk.id, "terminal": t.code if t else None, "customer_code": c.external_code if c else None,
            "incident_id": lk.incident_id, "is_locked": lk.is_locked, "lock_reason": lk.lock_reason,
            "locked_at": iso(lk.locked_at), "released_at": iso(lk.released_at), "release_reason": lk.release_reason}


def cart_dict(c: CartItem):
    return {"id": c.id, "sku": c.sku, "item_name": c.item_name, "price": float(c.price) if c.price is not None else None,
            "qty": c.qty, "status": c.status, "incident_id": c.incident_id, "added_at": iso(c.added_at)}


def terminal_dict(t: PosTerminal, db: Session):
    lk = db.scalars(sa.select(PosLock).where(PosLock.terminal_id == t.id, PosLock.is_locked.is_(True))
                    .order_by(PosLock.id.desc())).first()
    c = db.get(Customer, t.current_customer_id) if t.current_customer_id else None
    return {"id": t.id, "code": t.code, "name": t.name, "state": t.state, "customer_code": c.external_code if c else None,
            "last_seen_at": iso(t.last_seen_at), "lock": lock_dict(lk, db) if lk else None}


# ---------------------------------------------------------------- edge: sessions, cart, incidents
def checkin(db: Session, bus: Bus, customer_code, camera_code=None, track_id=None):
    """Pass scanned at the entry gate: open a visit and bind the camera track id to it."""
    st = store(db)
    cust = customer_by_code(db, customer_code)
    cam = camera_by_code(db, camera_code) if camera_code else None
    for old in db.scalars(sa.select(CustomerSession).where(CustomerSession.customer_id == cust.id,
                                                          CustomerSession.status == "ACTIVE")):
        old.status, old.ended_at = "LEFT", utcnow()
    s = CustomerSession(store_id=st.id, customer_id=cust.id, camera_id=cam.id if cam else None, track_id=track_id)
    db.add(s)
    db.flush()
    from .faces import link_checkin
    link_checkin(db, s, camera_code)
    bus.publish("session.started", {"customer_code": cust.external_code, "track_id": track_id,
                                    "camera": camera_code})
    return s


def _session_for_track(db: Session, track_id):
    if track_id is None:
        return None
    return db.scalars(sa.select(CustomerSession).where(CustomerSession.track_id == track_id,
                                                      CustomerSession.status == "ACTIVE")
                      .order_by(CustomerSession.entered_at.desc())).first()


def cart_event(db: Session, bus: Bus, action, customer_code=None, track_id=None, sku=None, label=None,
               camera_code=None):
    """The camera saw a pick ('pick') or a put-back ('putback')."""
    sess = None
    if customer_code:
        cust = customer_by_code(db, customer_code)
        sess = db.scalars(sa.select(CustomerSession).where(CustomerSession.customer_id == cust.id,
                                                          CustomerSession.status == "ACTIVE")).first()
    else:
        sess = _session_for_track(db, track_id)
        if not sess:
            return None
        cust = db.get(Customer, sess.customer_id)
    prod = db.scalar(sa.select(Product).where(Product.sku == sku)) if sku else None
    cam = camera_by_code(db, camera_code) if camera_code else None
    if action == "pick":
        it = CartItem(customer_id=cust.id, session_id=sess.id if sess else None, sku=sku,
                      item_name=prod.name if prod else (label or "unknown item"), price=prod.price if prod else None,
                      camera_id=cam.id if cam else None)
        db.add(it)
    else:
        it = db.scalars(sa.select(CartItem).where(CartItem.customer_id == cust.id, CartItem.status == "IN_CART",
                                                 CartItem.sku == sku).order_by(CartItem.id.desc())).first()
        if not it:
            return None
        it.status = "REMOVED"
    db.flush()
    bus.publish("cart.updated", {"customer_code": cust.external_code, "action": action, "item": cart_dict(it)})
    return it


def ingest_incident(db: Session, bus: Bus, p: dict, node: str):
    """Webhook from the edge worker. Idempotent on event_uid (edge retries are safe)."""
    old = db.scalar(sa.select(SecurityIncident).where(SecurityIncident.event_uid == p["event_uid"]))
    if old:
        return old, False
    st = store(db)
    cfg = settings(db, st.id)
    cam = camera_by_code(db, p["camera_code"])
    sess = None
    if p.get("customer_code"):
        cust = customer_by_code(db, p["customer_code"])
        sess = db.scalars(sa.select(CustomerSession).where(CustomerSession.customer_id == cust.id,
                                                          CustomerSession.status == "ACTIVE")).first()
    else:
        sess = _session_for_track(db, p.get("track_id"))
        cust = db.get(Customer, sess.customer_id) if sess else None
    ev_at = datetime.fromtimestamp(p["event_ts"], timezone.utc)
    inc = SecurityIncident(event_uid=p["event_uid"], store_id=st.id, camera_id=cam.id,
                           customer_id=cust.id if cust else None, session_id=sess.id if sess else None,
                           track_id=p.get("track_id"), behavior_type=p["behavior_type"],
                           confidence=float(p["confidence"]), severity=severity_for(p["behavior_type"], p["confidence"]),
                           model_name=p.get("model_name"), event_at=ev_at, details=p.get("details") or {})
    db.add(inc)
    db.flush()
    from .faces import link_incident
    link_incident(db, inc, p["camera_code"])
    pre, post = float(p.get("pre_event_s", cfg["buffer.pre_s"])), float(p.get("post_event_s", cfg["buffer.post_s"]))
    db.add(IncidentClip(incident_id=inc.id, status="PENDING", pre_event_s=pre, post_event_s=post,
                        started_at=ev_at - timedelta(seconds=pre), ended_at=ev_at + timedelta(seconds=post),
                        retain_until=utcnow() + timedelta(days=int(cfg["clip_retention_days"]))))
    # the most recent picked item is the likely one (used if the item is surrendered)
    if cust:
        last = db.scalars(sa.select(CartItem).where(CartItem.customer_id == cust.id, CartItem.status == "IN_CART",
                                                   CartItem.incident_id.is_(None)).order_by(CartItem.id.desc())).first()
        if last and inc.behavior_type == "CONCEALMENT":
            last.incident_id = inc.id
    db.flush()
    db.refresh(inc)
    inc.alert_text = incident_text(inc, "en", locked=bool(cust and inc.behavior_type in cfg["lock_on"]))
    audit(db, f"edge:{node}", "incident.created", "incident", inc.id,
          {"behavior": inc.behavior_type, "confidence": inc.confidence, "camera": cam.code})
    flag = refresh_flag(db, bus, cust) if cust else None
    # customer already standing at a till? put the hold on now
    locked_terms = []
    if flag:
        for t in db.scalars(sa.select(PosTerminal).where(PosTerminal.current_customer_id == cust.id,
                                                         PosTerminal.state.in_(("SCANNING", "IDLE")))):
            _lock(db, bus, t, cust, inc, flag["reason"], actor="system")
            locked_terms.append(t.code)
    db.flush()
    bus.publish("incident.created", incident_dict(inc))
    return inc, True


def attach_clip(db: Session, bus: Bus, event_uid, data: bytes, meta: dict, media_dir, node):
    inc = db.scalar(sa.select(SecurityIncident).where(SecurityIncident.event_uid == event_uid))
    if not inc:
        raise HTTPException(404, "unknown event")
    from .config import get_settings
    ext = {"video/mp4": "mp4", "video/webm": "webm"}.get(meta.get("mime_type", "video/mp4"), "mp4")
    clip = inc.clips[-1] if inc.clips else IncidentClip(incident_id=inc.id)
    if clip.id is None:
        db.add(clip)
        db.flush()
    if get_settings().clip_store == "db":
        db.merge(ClipBlob(clip_id=clip.id, data=data))
        rel = f"db:{clip.id}"
    else:
        rel = f"clips/{inc.event_at:%Y/%m/%d}/incident_{inc.id}_{event_uid[:8]}.{ext}"
        path = media_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    clip.status, clip.storage_path, clip.size_bytes = "READY", rel, len(data)
    clip.sha256 = hashlib.sha256(data).hexdigest()
    for k in ("mime_type", "codec", "width", "height", "fps", "frame_count", "duration_s", "pre_event_s",
              "post_event_s", "faces_blurred"):
        if k in meta:
            setattr(clip, k, meta[k])
    if "started_ts" in meta:
        clip.started_at = datetime.fromtimestamp(meta["started_ts"], timezone.utc)
    if "ended_ts" in meta:
        clip.ended_at = datetime.fromtimestamp(meta["ended_ts"], timezone.utc)
    audit(db, f"edge:{node}", "clip.uploaded", "incident", inc.id, {"bytes": len(data), "sha256": clip.sha256})
    db.flush()
    bus.publish("incident.clip_ready", {"id": inc.id, "clip": clip_dict(clip)})
    return clip


# ---------------------------------------------------------------- POS interlock
def _active_lock(db: Session, terminal: PosTerminal):
    return db.scalars(sa.select(PosLock).where(PosLock.terminal_id == terminal.id, PosLock.is_locked.is_(True))
                      .order_by(PosLock.id.desc())).first()


def _lock(db, bus, terminal, customer, incident, reason, actor):
    lk = PosLock(terminal_id=terminal.id, customer_id=customer.id if customer else None,
                 incident_id=incident.id if incident else None, lock_reason=reason[:300])
    db.add(lk)
    terminal.state, terminal.current_customer_id = "LOCKED", customer.id if customer else terminal.current_customer_id
    db.flush()
    audit(db, actor, "pos.locked", "terminal", terminal.code, {"lock_id": lk.id, "incident_id": lk.incident_id,
                                                               "customer": customer.external_code if customer else None})
    bus.publish("pos.locked", lock_dict(lk, db))
    return lk


def _release(db, bus, lk: PosLock, why, staff=None, actor="system"):
    lk.is_locked, lk.released_at, lk.release_reason = False, utcnow(), why
    lk.released_by = staff.id if staff else None
    t = db.get(PosTerminal, lk.terminal_id)
    if not _active_lock(db, t):
        t.state = "SCANNING" if t.current_customer_id else "IDLE"
    audit(db, staff.username if staff else actor, "pos.unlocked", "terminal", t.code,
          {"lock_id": lk.id, "release_reason": why}, actor_id=staff.id if staff else None)
    db.flush()
    bus.publish("pos.unlocked", lock_dict(lk, db))


def check_flag(db: Session, bus: Bus, terminal_code, customer_code, staff):
    """POS pre-billing check. Locks the terminal when the customer has an active flag."""
    t = terminal_by_code(db, terminal_code)
    t.last_seen_at = utcnow()
    lk = _active_lock(db, t)
    if lk:
        cur = db.get(Customer, lk.customer_id) if lk.customer_id else None
        if not cur or cur.external_code != customer_code.strip().upper():
            raise HTTPException(423, {"message": "terminal is locked for another customer", "lock": lock_dict(lk, db)})
    cust = customer_by_code(db, customer_code)
    flag, source = get_flag(db, bus, cust)
    t.current_customer_id = cust.id
    if flag:
        overridden = db.scalars(sa.select(PosLock).where(
            PosLock.terminal_id == t.id, PosLock.customer_id == cust.id, PosLock.release_reason == "MANUAL_OVERRIDE",
            PosLock.released_at >= utcnow() - OVERRIDE_GRACE)).first()
        if overridden and not lk:
            t.state = "SCANNING"
            audit(db, staff.username, "pos.check_flag", "terminal", t.code,
                  {"customer": cust.external_code, "result": "OVERRIDDEN"}, actor_id=staff.id)
            return {"status": "OVERRIDDEN", "locked": False, "flag": flag, "source": source,
                    "message": "Flag still open, but a supervisor overrode the hold for this checkout.",
                    "cart": cart_for(db, cust)}
        if not lk:
            inc = db.get(SecurityIncident, flag["incident_ids"][-1])
            lk = _lock(db, bus, t, cust, inc, f"Hold pending staff review: {flag['reason']}", actor=staff.username)
        incs = db.scalars(sa.select(SecurityIncident).options(selectinload(SecurityIncident.clips))
                          .where(SecurityIncident.id.in_(flag["incident_ids"]))).all()
        return {"status": "FLAGGED", "locked": True, "source": source, "flag": flag, "lock": lock_dict(lk, db),
                "incidents": [incident_dict(i) for i in incs],
                "message": "Billing is on hold until a supervisor reviews the clip."}
    t.state = "SCANNING"
    audit(db, staff.username, "pos.check_flag", "terminal", t.code, {"customer": cust.external_code, "result": "CLEAR"},
          actor_id=staff.id)
    return {"status": "CLEAR", "locked": False, "source": source, "cart": cart_for(db, cust)}


def cart_for(db: Session, cust: Customer):
    return [cart_dict(c) for c in db.scalars(sa.select(CartItem).where(
        CartItem.customer_id == cust.id, CartItem.status == "IN_CART").order_by(CartItem.id))]


def resolve_incident(db: Session, bus: Bus, incident_id, action, staff, note=""):
    if action not in RESOLVE_ACTIONS:
        raise HTTPException(422, f"action must be one of {sorted(RESOLVE_ACTIONS)}")
    inc = db.get(SecurityIncident, incident_id)
    if not inc:
        raise HTTPException(404, f"no incident {incident_id}")
    if inc.status == "RESOLVED":
        raise HTTPException(409, f"incident {incident_id} is already resolved ({inc.resolution})")
    status, resolution, release = RESOLVE_ACTIONS[action]
    if action == "escalate" and inc.status == "ESCALATED":
        raise HTTPException(409, "already escalated")
    inc.status, inc.reviewed_by = status, staff.id
    if status == "RESOLVED":
        inc.resolution, inc.resolved_by, inc.resolved_at = resolution, staff.id, utcnow()
    inc.resolution_note = (note or "").strip()[:500] or inc.resolution_note
    if action == "surrendered":
        for it in db.scalars(sa.select(CartItem).where(CartItem.incident_id == inc.id, CartItem.status == "IN_CART")):
            it.status = "RETURNED"
    audit(db, staff.username, f"incident.{action}", "incident", inc.id, {"note": note}, actor_id=staff.id)
    db.flush()
    released = []
    if inc.customer_id:
        cust = db.get(Customer, inc.customer_id)
        flag = refresh_flag(db, bus, cust)
        if not flag:     # nothing left open for this customer: lift every hold on them
            for lk in db.scalars(sa.select(PosLock).where(PosLock.customer_id == cust.id, PosLock.is_locked.is_(True))):
                _release(db, bus, lk, release or "ADMIN_CLEAR", staff)
                released.append(lk.id)
    db.refresh(inc)
    bus.publish("incident.updated", incident_dict(inc))
    return inc, released


def link_customer(db: Session, bus: Bus, incident_id, customer_code, staff):
    inc = db.get(SecurityIncident, incident_id)
    if not inc:
        raise HTTPException(404, f"no incident {incident_id}")
    cust = customer_by_code(db, customer_code)
    inc.customer_id = cust.id
    audit(db, staff.username, "incident.linked", "incident", inc.id, {"customer": cust.external_code}, actor_id=staff.id)
    db.flush()
    if inc.status != "RESOLVED":
        refresh_flag(db, bus, cust)
    db.refresh(inc)
    bus.publish("incident.updated", incident_dict(inc))
    return inc


def override_terminal(db: Session, bus: Bus, terminal_code, staff, reason):
    t = terminal_by_code(db, terminal_code)
    lk = _active_lock(db, t)
    if not lk:
        raise HTTPException(409, f"{terminal_code} is not locked")
    _release(db, bus, lk, "MANUAL_OVERRIDE", staff)
    audit(db, staff.username, "pos.override", "terminal", t.code, {"reason": reason, "lock_id": lk.id}, actor_id=staff.id)
    return lk


def manual_lock(db: Session, bus: Bus, terminal_code, staff, reason):
    t = terminal_by_code(db, terminal_code)
    if _active_lock(db, t):
        raise HTTPException(409, f"{terminal_code} is already locked")
    cust = db.get(Customer, t.current_customer_id) if t.current_customer_id else None
    return _lock(db, bus, t, cust, None, f"Manual hold by {staff.username}: {reason}", actor=staff.username)


def require_unlocked(db: Session, terminal: PosTerminal):
    """The interlock itself: every billing call goes through this."""
    lk = _active_lock(db, terminal)
    if lk:
        raise HTTPException(423, {"message": "POS locked: hold pending staff review", "lock": lock_dict(lk, db)})


def checkout(db: Session, bus: Bus, terminal_code, customer_code, lines, staff, returned_item_ids=(),
             accept_missing=False):
    """Bill the scanned lines. Compares them with the virtual cart first (NLP name
    matching when the camera did not see a SKU). Items seen but not scanned make the
    POS ask the cashier: scan them, mark them returned, or accept (logs an UNSCANNED
    incident for review; no hold)."""
    from nlp.matcher import FuzzyMatcher

    t = terminal_by_code(db, terminal_code)
    require_unlocked(db, t)
    cust = customer_by_code(db, customer_code)
    flag, _ = get_flag(db, bus, cust)
    if flag:
        overridden = db.scalars(sa.select(PosLock).where(
            PosLock.terminal_id == t.id, PosLock.customer_id == cust.id, PosLock.release_reason == "MANUAL_OVERRIDE",
            PosLock.released_at >= utcnow() - OVERRIDE_GRACE)).first()
        if not overridden:
            raise HTTPException(423, {"message": "customer has an active security flag: run check-flag first"})
    for iid in returned_item_ids:
        it = db.get(CartItem, iid)
        if it and it.customer_id == cust.id and it.status == "IN_CART":
            it.status = "RETURNED"
    db.flush()
    prods = {p.sku: p for p in db.scalars(sa.select(Product).where(Product.sku.in_([l["sku"] for l in lines])))}
    bill = []
    for l in lines:
        p = prods.get(l["sku"])
        if not p:
            raise HTTPException(422, f"unknown SKU {l['sku']}")
        bill.append({"sku": p.sku, "name": p.name, "qty": int(l.get("qty", 1)), "price": float(p.price)})
    # match the virtual cart against the bill
    units = []
    for b in bill:
        units += [dict(b)] * b["qty"]
    matcher = FuzzyMatcher()
    missing = []
    for it in db.scalars(sa.select(CartItem).where(CartItem.customer_id == cust.id, CartItem.status == "IN_CART")):
        k = next((j for j, u in enumerate(units) if it.sku and u["sku"] == it.sku), None)
        if k is None and not it.sku:
            scored = [(matcher.score(it.item_name, u["name"]), j) for j, u in enumerate(units)]
            scored = [x for x in scored if x[0] >= 0.6]
            k = max(scored)[1] if scored else None
        if k is None:
            missing.append(it)
        else:
            units.pop(k)
            it.status = "BILLED"
    if missing and not accept_missing:
        db.rollback()
        raise HTTPException(409, {"message": "items seen in the cart were not scanned",
                                  "missing": [cart_dict(m) for m in missing]})
    if missing:
        st = store(db)
        inc = SecurityIncident(event_uid=f"pos-{uuid.uuid4().hex}", store_id=st.id, customer_id=cust.id,
                               behavior_type="UNSCANNED", confidence=1.0, severity="LOW", event_at=utcnow(),
                               details={"missing": [cart_dict(m) for m in missing], "terminal": t.code})
        db.add(inc)
        db.flush()
        db.refresh(inc)
        inc.alert_text = incident_text(inc, "en")
        audit(db, staff.username, "incident.created", "incident", inc.id, {"behavior": "UNSCANNED"}, actor_id=staff.id)
        db.flush()
        bus.publish("incident.created", incident_dict(inc))
    total = round(sum(b["qty"] * b["price"] for b in bill), 2)
    tx = PosTransaction(terminal_id=t.id, customer_id=cust.id, cashier_id=staff.id, lines=bill, total=total)
    db.add(tx)
    t.state, t.current_customer_id = "IDLE", None
    for s in db.scalars(sa.select(CustomerSession).where(CustomerSession.customer_id == cust.id,
                                                        CustomerSession.status == "ACTIVE")):
        s.status, s.ended_at = "CHECKED_OUT", utcnow()
    db.flush()
    audit(db, staff.username, "pos.checkout", "terminal", t.code, {"tx": tx.id, "total": total}, actor_id=staff.id)
    bus.publish("pos.checkout", {"terminal": t.code, "customer_code": cust.external_code, "total": total,
                                 "unscanned": len(missing)})
    return {"transaction_id": tx.id, "total": total, "lines": bill, "unscanned_logged": len(missing)}
