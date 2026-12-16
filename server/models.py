"""Database schema (SQLAlchemy 2 ORM). This file is the single source of truth:
the Alembic migration, docs/reference/schema.sql and the ER diagram are all
generated from it (scripts/gen_docs.py).

Privacy rules built into the schema (DPDP Act 2023):
  * no table has a face IMAGE. Face recognition (off until the store confirms its
    consent notice / signage) keeps only a 128-number face embedding per
    visitor, AES-GCM encrypted (face_profiles.embedding_enc), under a
    pseudonymous visitor code. Profiles not seen for `face.retention_days` are
    deleted, and staff erase one on request (DPDP right to erasure);
  * customers are identified by `external_code`, the code on the store pass /
    QR they scan. `name` and `phone` exist because the spec lists them, but
    stay NULL unless ALLOW_CUSTOMER_PII is on (written consent);
  * clips are 10 s, heads blurred at the edge (`faces_blurred`), and deleted
    after the retention period unless an incident is escalated;
  * a POS lock is a HOLD pending staff review: only a person (users row)
    releases or escalates it, and every action lands in audit_log.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

JSONType = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


_clock = ContextVar("rg_clock", default=None)


def utcnow():
    """Current UTC time. Inside `frozen_at(...)` (history backfill) it returns that time instead."""
    fixed = _clock.get()
    return fixed if fixed is not None else datetime.now(timezone.utc)


@contextmanager
def frozen_at(when: datetime):
    """Make every utcnow() in this thread return `when` (used to write past store history)."""
    tok = _clock.set(when)
    try:
        yield
    finally:
        _clock.reset(tok)


class TS(sa.types.TypeDecorator):
    """Timezone-aware UTC timestamps on PostgreSQL and SQLite alike."""
    impl = sa.DateTime(timezone=True)
    cache_ok = True

    def process_bind_param(self, v, dialect):
        if v is not None and v.tzinfo is None:
            v = v.replace(tzinfo=timezone.utc)
        return v

    def process_result_value(self, v, dialect):
        if v is not None and v.tzinfo is None:
            v = v.replace(tzinfo=timezone.utc)
        return v


def enum_check(col, values):
    return sa.CheckConstraint(f"{col} IN ({', '.join(repr(v) for v in values)})", name=f"ck_%(table_name)s_{col}")


# Allowed values (kept as CHECK constraints, so the schema is readable and portable)
ROLES = ("ADMIN", "SUPERVISOR", "CASHIER")
CAMERA_STATUS = ("ONLINE", "OFFLINE", "DEGRADED")
CART_STATUS = ("IN_CART", "REMOVED", "BILLED", "RETURNED")
BEHAVIORS = ("CONCEALMENT", "DAMAGE", "UNSCANNED", "MANUAL")
INCIDENT_STATUS = ("OPEN", "RESOLVED", "ESCALATED")
RESOLUTIONS = ("FALSE_POSITIVE", "ITEM_SURRENDERED", "ITEM_PAID", "OTHER")
SEVERITY = ("HIGH", "MEDIUM", "LOW")
CLIP_STATUS = ("PENDING", "READY", "FAILED", "PURGED")
TERMINAL_STATE = ("IDLE", "SCANNING", "LOCKED", "OFFLINE")
LOCK_RELEASE = ("ADMIN_CLEAR", "ITEM_SURRENDERED", "ITEM_PAID", "MANUAL_OVERRIDE")
SESSION_STATUS = ("ACTIVE", "CHECKED_OUT", "LEFT")
TXN_STATUS = ("PAID", "VOID")


class Base(DeclarativeBase):
    metadata = sa.MetaData(naming_convention={
        "ix": "ix_%(table_name)s_%(column_0_name)s",
        "uq": "uq_%(table_name)s_%(column_0_name)s",
        "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
        "pk": "pk_%(table_name)s",
    })


class Store(Base):
    """One shop. Multi-store ready: every camera, terminal and incident belongs to a store."""
    __tablename__ = "stores"
    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(sa.String(20), unique=True)
    name: Mapped[str] = mapped_column(sa.String(120))
    city: Mapped[str | None] = mapped_column(sa.String(80))
    timezone: Mapped[str] = mapped_column(sa.String(40), default="Asia/Kolkata")
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow)


class User(Base):
    """Staff accounts (admins, supervisors, cashiers). Customers are NOT users."""
    __tablename__ = "users"
    __table_args__ = (enum_check("role", ROLES),)
    id: Mapped[int] = mapped_column(primary_key=True)
    store_id: Mapped[int | None] = mapped_column(sa.ForeignKey("stores.id"))
    username: Mapped[str] = mapped_column(sa.String(40), unique=True)
    display_name: Mapped[str] = mapped_column(sa.String(80))
    role: Mapped[str] = mapped_column(sa.String(12))
    pin_hash: Mapped[str] = mapped_column(sa.String(200))
    is_active: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow)
    last_login_at: Mapped[datetime | None] = mapped_column(TS)


class EdgeNode(Base):
    """An edge AI worker (a PC / Jetson near the cameras). Heartbeats feed System Health."""
    __tablename__ = "edge_nodes"
    id: Mapped[int] = mapped_column(primary_key=True)
    store_id: Mapped[int] = mapped_column(sa.ForeignKey("stores.id"))
    name: Mapped[str] = mapped_column(sa.String(60), unique=True)
    version: Mapped[str | None] = mapped_column(sa.String(40))
    model_info: Mapped[dict | None] = mapped_column(JSONType)
    last_heartbeat_at: Mapped[datetime | None] = mapped_column(TS)
    stats: Mapped[dict | None] = mapped_column(JSONType)       # fps, latency, cpu, disk, queue sizes


class Camera(Base):
    __tablename__ = "cameras"
    __table_args__ = (enum_check("status", CAMERA_STATUS),)
    id: Mapped[int] = mapped_column(primary_key=True)
    store_id: Mapped[int] = mapped_column(sa.ForeignKey("stores.id"), index=True)
    edge_node_id: Mapped[int | None] = mapped_column(sa.ForeignKey("edge_nodes.id"))
    code: Mapped[str] = mapped_column(sa.String(30), unique=True)        # e.g. CAM-F1-APPAREL
    name: Mapped[str] = mapped_column(sa.String(80))
    floor: Mapped[str] = mapped_column(sa.String(20))
    section: Mapped[str] = mapped_column(sa.String(60))
    stream_url: Mapped[str | None] = mapped_column(sa.String(300))      # rtsp://..., file path, sim://...
    is_entry: Mapped[bool] = mapped_column(default=False)               # entry gate camera (pass scan)
    status: Mapped[str] = mapped_column(sa.String(10), default="OFFLINE")
    last_heartbeat_at: Mapped[datetime | None] = mapped_column(TS)
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow)


class Customer(Base):
    """A shopper, known only by the code on their store pass / QR (external_code)."""
    __tablename__ = "customers"
    id: Mapped[int] = mapped_column(primary_key=True)
    external_code: Mapped[str] = mapped_column(sa.String(40), unique=True)
    name: Mapped[str | None] = mapped_column(sa.String(80))     # NULL unless ALLOW_CUSTOMER_PII + consent
    phone: Mapped[str | None] = mapped_column(sa.String(20))    # NULL unless ALLOW_CUSTOMER_PII + consent
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow)


class CustomerSession(Base):
    """One visit: from the pass scan at the entry to checkout. Links a camera
    track id (temporary, per visit) to the customer code, so an incident on a
    track can flag the right customer at the POS."""
    __tablename__ = "customer_sessions"
    __table_args__ = (enum_check("status", SESSION_STATUS),
                      sa.Index("ix_customer_sessions_track", "camera_id", "track_id", "status"))
    id: Mapped[int] = mapped_column(primary_key=True)
    store_id: Mapped[int] = mapped_column(sa.ForeignKey("stores.id"))
    customer_id: Mapped[int] = mapped_column(sa.ForeignKey("customers.id"), index=True)
    camera_id: Mapped[int | None] = mapped_column(sa.ForeignKey("cameras.id"))
    track_id: Mapped[int | None] = mapped_column()
    status: Mapped[str] = mapped_column(sa.String(12), default="ACTIVE")
    entered_at: Mapped[datetime] = mapped_column(TS, default=utcnow)
    ended_at: Mapped[datetime | None] = mapped_column(TS)


class Product(Base):
    __tablename__ = "products"
    id: Mapped[int] = mapped_column(primary_key=True)
    sku: Mapped[str] = mapped_column(sa.String(40), unique=True)
    name: Mapped[str] = mapped_column(sa.String(120))
    category: Mapped[str | None] = mapped_column(sa.String(60))
    price: Mapped[float] = mapped_column(sa.Numeric(10, 2))


class CartItem(Base):
    """Virtual cart: items the cameras saw a customer pick (or the POS scanned)."""
    __tablename__ = "cart_items"
    __table_args__ = (enum_check("status", CART_STATUS),)
    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[int] = mapped_column(sa.ForeignKey("customers.id"), index=True)
    session_id: Mapped[int | None] = mapped_column(sa.ForeignKey("customer_sessions.id"))
    sku: Mapped[str | None] = mapped_column(sa.String(40))
    item_name: Mapped[str] = mapped_column(sa.String(120))
    price: Mapped[float | None] = mapped_column(sa.Numeric(10, 2))
    qty: Mapped[int] = mapped_column(default=1)
    status: Mapped[str] = mapped_column(sa.String(10), default="IN_CART")
    camera_id: Mapped[int | None] = mapped_column(sa.ForeignKey("cameras.id"))
    incident_id: Mapped[int | None] = mapped_column(sa.ForeignKey("security_incidents.id"))
    added_at: Mapped[datetime] = mapped_column(TS, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(TS, default=utcnow, onupdate=utcnow)


class SecurityIncident(Base):
    __tablename__ = "security_incidents"
    __table_args__ = (enum_check("behavior_type", BEHAVIORS), enum_check("status", INCIDENT_STATUS),
                      enum_check("severity", SEVERITY),
                      sa.CheckConstraint("resolution IS NULL OR resolution IN ('FALSE_POSITIVE', 'ITEM_SURRENDERED', "
                                         "'ITEM_PAID', 'OTHER')", name="ck_%(table_name)s_resolution"),
                      sa.CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_%(table_name)s_confidence"),
                      sa.Index("ix_security_incidents_status_event", "status", "event_at"))
    id: Mapped[int] = mapped_column(primary_key=True)
    event_uid: Mapped[str] = mapped_column(sa.String(64), unique=True)   # from the edge: retries are idempotent
    store_id: Mapped[int] = mapped_column(sa.ForeignKey("stores.id"))
    camera_id: Mapped[int | None] = mapped_column(sa.ForeignKey("cameras.id"), index=True)
    customer_id: Mapped[int | None] = mapped_column(sa.ForeignKey("customers.id"), index=True)
    session_id: Mapped[int | None] = mapped_column(sa.ForeignKey("customer_sessions.id"))
    track_id: Mapped[int | None] = mapped_column()
    behavior_type: Mapped[str] = mapped_column(sa.String(12))
    confidence: Mapped[float] = mapped_column(sa.Float)
    severity: Mapped[str] = mapped_column(sa.String(6), default="MEDIUM")
    status: Mapped[str] = mapped_column(sa.String(10), default="OPEN")
    resolution: Mapped[str | None] = mapped_column(sa.String(18))
    alert_text: Mapped[str | None] = mapped_column(sa.Text)              # NLP sentence (English)
    model_name: Mapped[str | None] = mapped_column(sa.String(60))
    event_at: Mapped[datetime] = mapped_column(TS)
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow)
    reviewed_by: Mapped[int | None] = mapped_column(sa.ForeignKey("users.id"))
    resolved_by: Mapped[int | None] = mapped_column(sa.ForeignKey("users.id"))
    resolved_at: Mapped[datetime | None] = mapped_column(TS)
    resolution_note: Mapped[str | None] = mapped_column(sa.Text)
    details: Mapped[dict | None] = mapped_column(JSONType)              # scores per window, items, etc.

    # recognised visitor (face recognition on): NULL when off, unknown, or the profile was erased
    face_profile_id: Mapped[int | None] = mapped_column(sa.ForeignKey("face_profiles.id", ondelete="SET NULL"),
                                                        index=True)

    clips: Mapped[list["IncidentClip"]] = relationship(back_populates="incident", order_by="IncidentClip.id")
    camera: Mapped[Camera | None] = relationship()
    customer: Mapped[Customer | None] = relationship()


class FaceProfile(Base):
    """One recognised visitor (face recognition on). No photo: an encrypted face embedding
    (AES-GCM, key FACE_KEY) and a pseudonymous code. Deleted after `face.retention_days`
    without a visit (watchlisted: `face.watch_retention_days`), or at once on request."""
    __tablename__ = "face_profiles"
    id: Mapped[int] = mapped_column(primary_key=True)
    store_id: Mapped[int] = mapped_column(sa.ForeignKey("stores.id"))
    visitor_code: Mapped[str | None] = mapped_column(sa.String(16), unique=True)   # V-00001
    embedding_enc: Mapped[bytes] = mapped_column(sa.LargeBinary)     # nonce + AES-GCM(float32 vector)
    model: Mapped[str] = mapped_column(sa.String(40))                # embedding model (only same-model vectors match)
    samples: Mapped[int] = mapped_column(default=1)                  # sightings averaged into the embedding
    visit_count: Mapped[int] = mapped_column(default=1)
    first_seen_at: Mapped[datetime] = mapped_column(TS, default=utcnow)
    last_seen_at: Mapped[datetime] = mapped_column(TS, default=utcnow, index=True)
    customer_id: Mapped[int | None] = mapped_column(sa.ForeignKey("customers.id", ondelete="SET NULL"))
    watch: Mapped[bool] = mapped_column(default=False)               # staff watchlist (a person decides)
    watch_reason: Mapped[str | None] = mapped_column(sa.Text)
    watch_by: Mapped[int | None] = mapped_column(sa.ForeignKey("users.id"))
    watch_at: Mapped[datetime | None] = mapped_column(TS)
    updated_at: Mapped[datetime] = mapped_column(TS, default=utcnow, onupdate=utcnow)


class FaceSighting(Base):
    """A recognised visitor seen on a camera (one row per track, not per frame)."""
    __tablename__ = "face_sightings"
    __table_args__ = (sa.Index("ix_face_sightings_track", "track_id", "seen_at"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    profile_id: Mapped[int] = mapped_column(sa.ForeignKey("face_profiles.id", ondelete="CASCADE"), index=True)
    camera_id: Mapped[int | None] = mapped_column(sa.ForeignKey("cameras.id"))
    track_id: Mapped[int | None] = mapped_column()
    similarity: Mapped[float | None] = mapped_column(sa.Float)     # cosine to the profile, None = new profile
    seen_at: Mapped[datetime] = mapped_column(TS, default=utcnow)


class IncidentClip(Base):
    """Video metadata for the 10 s evidence clip (5 s before + 5 s after the event)."""
    __tablename__ = "incident_clips"
    __table_args__ = (enum_check("status", CLIP_STATUS),)
    id: Mapped[int] = mapped_column(primary_key=True)
    incident_id: Mapped[int] = mapped_column(sa.ForeignKey("security_incidents.id", ondelete="CASCADE"), index=True)
    status: Mapped[str] = mapped_column(sa.String(8), default="PENDING")
    storage_path: Mapped[str | None] = mapped_column(sa.String(300))   # relative to MEDIA_DIR
    mime_type: Mapped[str | None] = mapped_column(sa.String(40))
    codec: Mapped[str | None] = mapped_column(sa.String(20))
    width: Mapped[int | None] = mapped_column()
    height: Mapped[int | None] = mapped_column()
    fps: Mapped[float | None] = mapped_column(sa.Float)
    frame_count: Mapped[int | None] = mapped_column()
    duration_s: Mapped[float | None] = mapped_column(sa.Float)
    pre_event_s: Mapped[float | None] = mapped_column(sa.Float)
    post_event_s: Mapped[float | None] = mapped_column(sa.Float)
    started_at: Mapped[datetime | None] = mapped_column(TS)
    ended_at: Mapped[datetime | None] = mapped_column(TS)
    size_bytes: Mapped[int | None] = mapped_column(sa.BigInteger)
    sha256: Mapped[str | None] = mapped_column(sa.String(64))
    faces_blurred: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow)
    retain_until: Mapped[datetime | None] = mapped_column(TS)

    incident: Mapped[SecurityIncident] = relationship(back_populates="clips")


class ClipBlob(Base):
    """Clip bytes kept in the database (CLIP_STORE=db) for hosts without a persistent disk."""
    __tablename__ = "clip_blobs"
    clip_id: Mapped[int] = mapped_column(sa.ForeignKey("incident_clips.id", ondelete="CASCADE"), primary_key=True)
    data: Mapped[bytes] = mapped_column(sa.LargeBinary)


class PosTerminal(Base):
    __tablename__ = "pos_terminals"
    __table_args__ = (enum_check("state", TERMINAL_STATE),)
    id: Mapped[int] = mapped_column(primary_key=True)
    store_id: Mapped[int] = mapped_column(sa.ForeignKey("stores.id"))
    code: Mapped[str] = mapped_column(sa.String(20), unique=True)        # e.g. POS-1
    name: Mapped[str] = mapped_column(sa.String(60))
    state: Mapped[str] = mapped_column(sa.String(10), default="IDLE")
    current_customer_id: Mapped[int | None] = mapped_column(sa.ForeignKey("customers.id"))
    last_seen_at: Mapped[datetime | None] = mapped_column(TS)


class PosLock(Base):
    """A billing hold on a terminal for a flagged customer. is_locked stays true
    until a staff member clears it, the item is surrendered/paid, or a
    supervisor overrides it manually."""
    __tablename__ = "pos_locks"
    __table_args__ = (sa.CheckConstraint("release_reason IS NULL OR release_reason IN ('ADMIN_CLEAR', "
                                         "'ITEM_SURRENDERED', 'ITEM_PAID', 'MANUAL_OVERRIDE')",
                                         name="ck_%(table_name)s_release_reason"),
                      sa.Index("ix_pos_locks_active", "terminal_id", "is_locked"))
    id: Mapped[int] = mapped_column(primary_key=True)
    terminal_id: Mapped[int] = mapped_column(sa.ForeignKey("pos_terminals.id"))
    customer_id: Mapped[int | None] = mapped_column(sa.ForeignKey("customers.id"), index=True)
    incident_id: Mapped[int | None] = mapped_column(sa.ForeignKey("security_incidents.id"))
    is_locked: Mapped[bool] = mapped_column(default=True)
    lock_reason: Mapped[str] = mapped_column(sa.String(300))
    locked_at: Mapped[datetime] = mapped_column(TS, default=utcnow)
    released_at: Mapped[datetime | None] = mapped_column(TS)
    released_by: Mapped[int | None] = mapped_column(sa.ForeignKey("users.id"))
    release_reason: Mapped[str | None] = mapped_column(sa.String(18))
    updated_at: Mapped[datetime] = mapped_column(TS, default=utcnow, onupdate=utcnow)


class PosTransaction(Base):
    """A completed bill. Only possible when the terminal has no active lock."""
    __tablename__ = "pos_transactions"
    __table_args__ = (enum_check("status", TXN_STATUS),)
    id: Mapped[int] = mapped_column(primary_key=True)
    terminal_id: Mapped[int] = mapped_column(sa.ForeignKey("pos_terminals.id"))
    customer_id: Mapped[int | None] = mapped_column(sa.ForeignKey("customers.id"))
    cashier_id: Mapped[int | None] = mapped_column(sa.ForeignKey("users.id"))
    lines: Mapped[list] = mapped_column(JSONType)
    total: Mapped[float] = mapped_column(sa.Numeric(10, 2))
    status: Mapped[str] = mapped_column(sa.String(6), default="PAID")
    created_at: Mapped[datetime] = mapped_column(TS, default=utcnow)


class StoreSetting(Base):
    """Tunable settings (thresholds, buffer lengths, cooldowns), pushed to the edge on change."""
    __tablename__ = "store_settings"
    store_id: Mapped[int] = mapped_column(sa.ForeignKey("stores.id"), primary_key=True)
    key: Mapped[str] = mapped_column(sa.String(60), primary_key=True)
    value: Mapped[dict | list | float | int | str | bool] = mapped_column(JSONType)
    updated_at: Mapped[datetime] = mapped_column(TS, default=utcnow, onupdate=utcnow)
    updated_by: Mapped[int | None] = mapped_column(sa.ForeignKey("users.id"))


class AuditLog(Base):
    """Who did what, when: every review, lock, unlock, override and config change."""
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(primary_key=True)
    at: Mapped[datetime] = mapped_column(TS, default=utcnow, index=True)
    actor_id: Mapped[int | None] = mapped_column(sa.ForeignKey("users.id"))
    actor: Mapped[str] = mapped_column(sa.String(80))          # username, "edge:<node>" or "system"
    action: Mapped[str] = mapped_column(sa.String(40))
    entity: Mapped[str] = mapped_column(sa.String(30))
    entity_id: Mapped[str | None] = mapped_column(sa.String(40))
    details: Mapped[dict | None] = mapped_column(JSONType)


# Defaults for store_settings (the Store Configuration page edits these)
DEFAULT_SETTINGS = {
    "threshold.CONCEALMENT": 0.70,   # GUESS: ST-GCN probability needed (on 2 of the last 3 windows)
    "threshold.DAMAGE": 0.75,        # GUESS
    "buffer.pre_s": 5.0,             # spec: 5 s before the event
    "buffer.post_s": 5.0,            # spec: 5 s after the event
    "cooldown_s": 30.0,              # GUESS: one alert per person+behaviour per 30 s
    "window_frames": 30,             # ST-GCN window: 30 frames = 2 s at 15 fps
    "lock_on": ["CONCEALMENT", "DAMAGE"],   # behaviours that put a hold on the POS
    "clip_retention_days": 30,       # GUESS: delete clips of closed incidents after 30 days
    # Face recognition (server/faces.py). OFF until an admin confirms the consent notice is up
    # (face.signage_confirmed = 1): DPDP Act 2023 needs notice + consent before processing.
    "face.enabled": 0,
    "face.signage_confirmed": 0,
    "face.match_threshold": 0.363,   # cosine similarity, OpenCV SFace's published threshold (LFW)
    "face.retention_days": 30,       # GUESS: delete visitor profiles not seen for 30 days
    "face.watch_retention_days": 180,   # GUESS: watchlisted profiles kept longer, still not forever
    "face.watch_alerts": 1,          # tell staff when a watchlisted visitor is seen (never an automatic hold)
}
