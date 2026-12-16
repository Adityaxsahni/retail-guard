"""Face recognition on the store server: match, remember and forget visitors.

The edge box turns a face into a 128-number embedding (OpenCV YuNet + SFace,
edge/faces.py) and sends only that vector, never a face picture. Here it is
matched against the store's visitor profiles by cosine similarity:

  * similar enough (>= face.match_threshold)  -> the same visitor: the profile's
    embedding becomes the running mean, last_seen moves, a new visit is counted
    after 30 minutes away;
  * otherwise                                  -> a new pseudonymous visitor V-00042.

Rules this module keeps (DPDP Act 2023; see docs/privacy.md):
  * nothing runs unless an admin turned face.enabled on, and that needs
    face.signage_confirmed (the consent notice is up at the entrance);
  * embeddings are stored AES-GCM encrypted (FACE_KEY), never as images;
  * profiles are deleted after face.retention_days without a visit (watchlisted
    ones after face.watch_retention_days), and at once on request (erase());
  * a watchlist match only TELLS staff ("face.watch" alert). It never holds a
    till, opens an incident or blocks anyone: a person decides;
  * every watchlist change, profile view and erasure is in the audit log.
"""
import base64
import hashlib
import logging
import os
import threading
from datetime import timedelta

import numpy as np
import sqlalchemy as sa
from fastapi import HTTPException
from sqlalchemy.orm import Session

from .bus import Bus
from .config import get_settings
from .models import (Camera, Customer, CustomerSession, FaceProfile, FaceSighting, SecurityIncident, User, utcnow)

log = logging.getLogger("retailguard.faces")

NEW_VISIT_AFTER = timedelta(minutes=30)     # GUESS: away this long = a new visit
TRACK_LINK_WINDOW = timedelta(minutes=15)   # an incident / check-in on this track uses a sighting this recent
MAX_SAMPLES = 20                            # running mean weight cap: old looks fade slowly


# ---------------------------------------------------------------- encryption at rest
_key = None


def _cipher():
    """AES-256-GCM. FACE_KEY = 32 random bytes, base64 (python -c "import os,base64;print(base64.b64encode(os.urandom(32)).decode())");
    any other long random string is hashed to a key.
    Without it a key is derived from TOKEN_SECRET (works, but rotating that secret then makes old profiles
    unreadable: set FACE_KEY in production)."""
    global _key
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    if _key is None:
        raw = os.environ.get("FACE_KEY", "").strip()
        if raw:
            try:
                _key = base64.b64decode(raw, validate=True)
            except Exception:
                _key = b""
            if len(_key) != 32:             # any other secret string: hash it to 32 bytes
                _key = hashlib.sha256(b"retailguard-face-key|" + raw.encode()).digest()
        else:
            log.warning("FACE_KEY not set: deriving the face-embedding key from TOKEN_SECRET")
            _key = hashlib.sha256(b"retailguard-face-embeddings|" + get_settings().token_secret.encode()).digest()
    return AESGCM(_key)


def encrypt(vec: np.ndarray) -> bytes:
    nonce = os.urandom(12)
    return nonce + _cipher().encrypt(nonce, np.asarray(vec, np.float32).tobytes(), b"face-v1")


def decrypt(blob: bytes) -> np.ndarray:
    return np.frombuffer(_cipher().decrypt(blob[:12], blob[12:], b"face-v1"), np.float32)


def parse_embedding(b64: str) -> np.ndarray:
    try:
        v = np.frombuffer(base64.b64decode(b64), np.float32)
    except Exception:
        raise HTTPException(422, "embedding must be base64 float32")
    if not 32 <= v.size <= 1024 or not np.isfinite(v).all():
        raise HTTPException(422, "embedding must have 32-1024 finite values")
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        raise HTTPException(422, "embedding is all zeros")
    return (v / n).astype(np.float32)


# ---------------------------------------------------------------- in-memory gallery (decrypted once)
class _Gallery:
    """Decrypted, normalised embeddings per model, rebuilt when the table changes."""

    def __init__(self):
        self.lock = threading.Lock()
        self.sig = None
        self.ids: dict[str, list[int]] = {}
        self.mat: dict[str, np.ndarray] = {}

    def _signature(self, db):
        return tuple(db.execute(sa.select(sa.func.count(FaceProfile.id), sa.func.max(FaceProfile.id))).one())

    def get(self, db, model):
        sig = self._signature(db)
        with self.lock:
            if sig != self.sig:
                ids, vecs, bad = {}, {}, []
                for pid, m, blob in db.execute(sa.select(FaceProfile.id, FaceProfile.model, FaceProfile.embedding_enc)):
                    try:
                        v = decrypt(blob)
                    except Exception:          # wrong key: never crash the store
                        bad.append(pid)
                        continue
                    ids.setdefault(m, []).append(pid)
                    vecs.setdefault(m, []).append(v)
                if bad:
                    # Profiles written under another FACE_KEY can never be matched again: erase them once
                    # (one log line), instead of skipping them on every rebuild.
                    drop_unreadable(db, bad)
                    sig = self._signature(db)
                self.ids = ids
                self.mat = {m: np.stack(v) for m, v in vecs.items()}
                self.sig = sig
            return self.ids.get(model, []), self.mat.get(model)

    def update(self, model, pid, vec):
        with self.lock:
            if model in self.ids and pid in self.ids[model]:
                self.mat[model][self.ids[model].index(pid)] = vec

    def reset(self):
        with self.lock:
            self.sig = None


gallery = _Gallery()


# ---------------------------------------------------------------- helpers
def _settings(db):
    from .services import settings, store
    st = store(db)
    return st, settings(db, st.id)


def enabled(cfg) -> bool:
    return bool(int(cfg.get("face.enabled", 0))) and bool(int(cfg.get("face.signage_confirmed", 0)))


def profile_dict(p: FaceProfile, db: Session, full=False):
    cust = db.get(Customer, p.customer_id) if p.customer_id else None
    from .services import iso
    d = {"visitor_code": p.visitor_code, "visit_count": p.visit_count, "first_seen_at": iso(p.first_seen_at),
         "last_seen_at": iso(p.last_seen_at), "customer_code": cust.external_code if cust else None,
         "watch": p.watch, "watch_reason": p.watch_reason, "watch_at": iso(p.watch_at),
         "watch_by": (db.get(User, p.watch_by).display_name if p.watch_by and db.get(User, p.watch_by) else None),
         "model": p.model,
         "incidents": db.scalar(sa.select(sa.func.count()).select_from(SecurityIncident)
                                .where(SecurityIncident.face_profile_id == p.id))}
    if full:
        cams = {c.id: c for c in db.scalars(sa.select(Camera))}
        d["sightings"] = [{"at": iso(s.seen_at), "camera": cams[s.camera_id].name if s.camera_id in cams else None,
                           "camera_code": cams[s.camera_id].code if s.camera_id in cams else None,
                           "track_id": s.track_id, "similarity": round(s.similarity, 3) if s.similarity else None}
                          for s in db.scalars(sa.select(FaceSighting).where(FaceSighting.profile_id == p.id)
                                              .order_by(FaceSighting.seen_at.desc()).limit(50))]
        d["incident_list"] = [{"id": i.id, "behavior_type": i.behavior_type, "status": i.status,
                               "resolution": i.resolution, "event_at": iso(i.event_at)}
                              for i in db.scalars(sa.select(SecurityIncident)
                                                  .where(SecurityIncident.face_profile_id == p.id)
                                                  .order_by(SecurityIncident.event_at.desc()).limit(50))]
    return d


def recent_watch(db: Session, minutes=30):
    """Watchlisted visitors seen in the last `minutes`, newest first, with where (Live page banner)."""
    from .services import iso
    since = utcnow() - timedelta(minutes=minutes)
    out = []
    for p in db.scalars(sa.select(FaceProfile).where(FaceProfile.watch.is_(True), FaceProfile.last_seen_at >= since)
                        .order_by(FaceProfile.last_seen_at.desc()).limit(10)):
        s = db.scalars(sa.select(FaceSighting).where(FaceSighting.profile_id == p.id)
                       .order_by(FaceSighting.seen_at.desc())).first()
        cam = db.get(Camera, s.camera_id) if s and s.camera_id else None
        out.append({"visitor_code": p.visitor_code, "seen_at": iso(p.last_seen_at), "reason": p.watch_reason,
                    "camera": cam.name if cam else None, "camera_code": cam.code if cam else None,
                    "track_id": s.track_id if s else None})
    return out


def by_code(db: Session, code) -> FaceProfile:
    p = db.scalar(sa.select(FaceProfile).where(FaceProfile.visitor_code == code))
    if not p:
        raise HTTPException(404, "no such visitor (it may have been erased or expired)")
    return p


# ---------------------------------------------------------------- edge: a face was seen
def observe(db: Session, bus: Bus, camera_code, track_id, embedding_b64, model, quality=None):
    """One embedding per person track from the edge. -> what the edge shows on its overlay."""
    st, cfg = _settings(db)
    if not enabled(cfg):
        return {"enabled": False}
    vec = parse_embedding(embedding_b64)
    model = (model or "unknown")[:40]
    now = utcnow()
    ids, mat = gallery.get(db, model)
    best, sim = None, None
    if mat is not None and len(ids) and mat.shape[1] == vec.size:
        sims = mat @ vec
        i = int(np.argmax(sims))
        if float(sims[i]) >= float(cfg["face.match_threshold"]):
            best, sim = db.get(FaceProfile, ids[i]), float(sims[i])
    is_new = best is None
    new_visit = False
    if best is None:
        best = FaceProfile(store_id=st.id, embedding_enc=encrypt(vec), model=model, samples=1, visit_count=1,
                           first_seen_at=now, last_seen_at=now)
        db.add(best)
        db.flush()
        best.visitor_code = f"V-{best.id:05d}"
        new_visit = True
    else:
        old = decrypt(best.embedding_enc)
        n = min(best.samples, MAX_SAMPLES)
        mean = old * n + vec
        mean = (mean / max(float(np.linalg.norm(mean)), 1e-6)).astype(np.float32)
        best.embedding_enc, best.samples = encrypt(mean), best.samples + 1
        gallery.update(model, best.id, mean)
        if now - best.last_seen_at > NEW_VISIT_AFTER:
            best.visit_count += 1
            new_visit = True
        best.last_seen_at = now
    cam = db.scalar(sa.select(Camera).where(Camera.code == camera_code)) if camera_code else None
    db.add(FaceSighting(profile_id=best.id, camera_id=cam.id if cam else None, track_id=track_id, similarity=sim,
                        seen_at=now))
    # pass scanned on this track already? link the visitor to that customer code
    if track_id is not None and best.customer_id is None:
        sess = db.scalars(sa.select(CustomerSession).where(CustomerSession.track_id == track_id,
                                                          CustomerSession.status == "ACTIVE")
                          .order_by(CustomerSession.entered_at.desc())).first()
        if sess:
            best.customer_id = sess.customer_id
    db.flush()
    out = {"enabled": True, "visitor_code": best.visitor_code, "new": is_new, "visits": best.visit_count,
           "watch": best.watch, "similarity": round(sim, 3) if sim is not None else None}
    if best.watch and new_visit and int(cfg.get("face.watch_alerts", 1)):
        from .services import audit, iso
        alert = {"visitor_code": best.visitor_code, "camera": camera_code,
                 "camera_name": cam.name if cam else camera_code, "track_id": track_id, "at": iso(now),
                 "reason": best.watch_reason, "visits": best.visit_count,
                 "note": "Watchlisted visitor seen. Look, don't act on the match alone: staff decide."}
        bus.publish("face.watch", alert)
        audit(db, "system", "face.watch_seen", "face_profile", best.visitor_code, {"camera": camera_code})
    return out


def visitor_for_track(db: Session, camera_code, track_id):
    """Recent sighting on this track (same camera first, then any camera: the simulator keeps ids)."""
    if track_id is None:
        return None
    since = utcnow() - TRACK_LINK_WINDOW
    q = sa.select(FaceSighting).where(FaceSighting.track_id == track_id, FaceSighting.seen_at >= since)
    cam = db.scalar(sa.select(Camera).where(Camera.code == camera_code)) if camera_code else None
    s = None
    if cam:
        s = db.scalars(q.where(FaceSighting.camera_id == cam.id).order_by(FaceSighting.seen_at.desc())).first()
    s = s or db.scalars(q.order_by(FaceSighting.seen_at.desc())).first()
    return db.get(FaceProfile, s.profile_id) if s else None


def link_incident(db: Session, inc: SecurityIncident, camera_code):
    p = visitor_for_track(db, camera_code, inc.track_id)
    if p is None:
        return None
    inc.face_profile_id = p.id
    if p.customer_id is None and inc.customer_id is not None:
        p.customer_id = inc.customer_id
    return p


def link_checkin(db: Session, session: CustomerSession, camera_code):
    p = visitor_for_track(db, camera_code, session.track_id)
    if p is not None and p.customer_id is None:
        p.customer_id = session.customer_id
    return p


# ---------------------------------------------------------------- staff actions
def set_watch(db: Session, code, watch: bool, reason, staff):
    from .services import audit
    p = by_code(db, code)
    if watch and not (reason or "").strip():
        raise HTTPException(422, "say why this visitor goes on the watchlist (it is kept in the audit log)")
    p.watch = watch
    p.watch_reason = reason.strip() if watch else None
    p.watch_by = staff.id if watch else None
    p.watch_at = utcnow() if watch else None
    audit(db, staff.username, "face.watch" if watch else "face.unwatch", "face_profile", code,
          {"reason": reason}, actor_id=staff.id)
    db.flush()
    return p


def erase(db: Session, code, reason, staff):
    """Delete a visitor's profile and sightings now (DPDP right to erasure). Incidents stay, unlinked."""
    from .services import audit
    p = by_code(db, code)
    for inc in db.scalars(sa.select(SecurityIncident).where(SecurityIncident.face_profile_id == p.id)):
        inc.face_profile_id = None
    db.execute(sa.delete(FaceSighting).where(FaceSighting.profile_id == p.id))
    db.delete(p)
    audit(db, staff.username, "face.erase", "face_profile", code, {"reason": reason}, actor_id=staff.id)
    db.flush()
    gallery.reset()


def purge(db: Session):
    """Retention: drop profiles not seen for face.retention_days (watchlisted: face.watch_retention_days)
    and sightings older than face.retention_days. Returns how many profiles went."""
    from .services import audit
    _, cfg = _settings(db)
    now = utcnow()
    keep = now - timedelta(days=int(cfg["face.retention_days"]))
    keep_watch = now - timedelta(days=int(cfg["face.watch_retention_days"]))
    old = list(db.scalars(sa.select(FaceProfile).where(sa.or_(
        sa.and_(FaceProfile.watch.is_(False), FaceProfile.last_seen_at < keep),
        sa.and_(FaceProfile.watch.is_(True), FaceProfile.last_seen_at < keep_watch)))))
    for p in old:
        for inc in db.scalars(sa.select(SecurityIncident).where(SecurityIncident.face_profile_id == p.id)):
            inc.face_profile_id = None
        db.execute(sa.delete(FaceSighting).where(FaceSighting.profile_id == p.id))
        db.delete(p)
    db.execute(sa.delete(FaceSighting).where(FaceSighting.seen_at < keep))
    if old:
        audit(db, "system", "face.retention_purge", "face_profile", None, {"profiles": len(old)})
        gallery.reset()
    db.flush()
    return len(old)


def drop_unreadable(db: Session, ids):
    """Delete profiles the current FACE_KEY cannot decrypt (the key was changed). Incidents stay, unlinked."""
    from .services import audit
    db.execute(sa.update(SecurityIncident).values(face_profile_id=None)
               .where(SecurityIncident.face_profile_id.in_(ids)))
    db.execute(sa.delete(FaceSighting).where(FaceSighting.profile_id.in_(ids)))
    db.execute(sa.delete(FaceProfile).where(FaceProfile.id.in_(ids)))
    audit(db, "system", "face.key_changed_purge", "face_profile", None, {"profiles": len(ids)})
    db.flush()
    log.warning("FACE_KEY changed: erased %d face profiles written with the old key (they cannot be read)", len(ids))


def erase_all(db: Session, staff, reason):
    """Turning recognition off can also wipe every profile (settings page offers it)."""
    from .services import audit
    n = db.scalar(sa.select(sa.func.count(FaceProfile.id)))
    db.execute(sa.update(SecurityIncident).values(face_profile_id=None).where(SecurityIncident.face_profile_id.isnot(None)))
    db.execute(sa.delete(FaceSighting))
    db.execute(sa.delete(FaceProfile))
    audit(db, staff.username, "face.erase_all", "face_profile", None, {"profiles": n, "reason": reason},
          actor_id=staff.id)
    db.flush()
    gallery.reset()
    return n
