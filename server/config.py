"""Settings, read from environment variables (or a .env file next to the repo).

Every value has a development default so `python -m server.live` works on a laptop with
no Docker. For a real store set at least DATABASE_URL, REDIS_URL,
EDGE_SECRET and TOKEN_SECRET (see .env.example).
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path=ROOT / ".env"):
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def _db_url(url):
    """Managed hosts hand out postgres:// or postgresql:// URLs; SQLAlchemy needs the psycopg 3 driver named."""
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]
    return url


def _bool(name, default):
    v = os.environ.get(name)
    return default if v is None else v.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Settings:
    # PostgreSQL in the real setup; a SQLite file when unset so the demo runs anywhere.
    database_url: str = field(default_factory=lambda: _db_url(os.environ.get(
        "DATABASE_URL", f"sqlite:///{(ROOT / 'data' / 'processed' / 'retailguard.db').as_posix()}")))
    # redis://host:6379/0. "fake" = in-process fakeredis (single process only, tests).
    redis_url: str = field(default_factory=lambda: os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/0"))
    # Shared secret the edge workers sign webhooks with (HMAC-SHA256).
    edge_secret: str = field(default_factory=lambda: os.environ.get("EDGE_SECRET", "dev-edge-secret-change-me"))
    # Secret used to sign staff login tokens.
    token_secret: str = field(default_factory=lambda: os.environ.get("TOKEN_SECRET", "dev-token-secret-change-me"))
    token_hours: float = float(os.environ.get("TOKEN_HOURS", "12"))
    # Where 10 s incident clips are stored (object storage stand-in).
    media_dir: Path = field(default_factory=lambda: Path(os.environ.get("MEDIA_DIR", ROOT / "data" / "media")))
    store_code: str = os.environ.get("STORE_CODE", "BLR-01")
    # "disk" (MEDIA_DIR) or "db" (clip bytes in the database: hosts with no persistent disk)
    clip_store: str = field(default_factory=lambda: os.environ.get("CLIP_STORE", "disk").strip().lower())
    # Seed demo users / store / cameras on first start.
    seed_demo: bool = field(default_factory=lambda: _bool("SEED_DEMO", True))
    # The spec lists name/phone on customers. We keep the columns (NULL) but the
    # API refuses to store them unless this is switched on with written consent.
    allow_customer_pii: bool = field(default_factory=lambda: _bool("ALLOW_CUSTOMER_PII", False))
    # Static Next.js export served at / (web/out). Empty = API only.
    frontend_dir: Path = field(default_factory=lambda: Path(os.environ.get("FRONTEND_DIR", ROOT / "web" / "out")))
    # Frames kept per camera in the Redis stream for the live grid (~5 s at 10 fps).
    frame_stream_len: int = int(os.environ.get("FRAME_STREAM_LEN", "50"))
    cors_origins: str = os.environ.get("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")


_settings = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def set_settings(s: Settings):
    """Tests and the demo launcher override settings before the app is built."""
    global _settings
    _settings = s
