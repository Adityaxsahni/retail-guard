"""Engine and sessions. PostgreSQL (DATABASE_URL=postgresql+psycopg://...) or SQLite."""
from contextlib import contextmanager

import sqlalchemy as sa
from sqlalchemy.orm import Session, sessionmaker

from .config import get_settings
from .models import Base

_engine = None
_Session = None


def make_engine(url):
    if url.startswith("sqlite"):
        from pathlib import Path
        p = url.split("///", 1)[-1]
        if p and p != ":memory:":
            Path(p).parent.mkdir(parents=True, exist_ok=True)
        eng = sa.create_engine(url, connect_args={"check_same_thread": False},
                               poolclass=sa.pool.StaticPool if p == ":memory:" else None)

        @sa.event.listens_for(eng, "connect")
        def _fk(dbapi_conn, _):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA journal_mode=WAL")
            cur.close()
        return eng
    return sa.create_engine(url, pool_pre_ping=True, pool_size=10, max_overflow=20)


def engine():
    global _engine, _Session
    if _engine is None:
        _engine = make_engine(get_settings().database_url)
        _Session = sessionmaker(_engine, expire_on_commit=False)
    return _engine


def reset():
    global _engine, _Session
    if _engine is not None:
        _engine.dispose()
    _engine = _Session = None


def init_schema():
    """Create tables. PostgreSQL in production should use `alembic upgrade head`
    instead; this is for SQLite / first demo start (same result, see tests)."""
    eng = engine()
    if eng.dialect.name == "postgresql":
        from .migrate import upgrade_head
        upgrade_head(eng)
    else:
        Base.metadata.create_all(eng)
        _sqlite_add_columns(eng)


def _sqlite_add_columns(eng):
    """create_all does not add columns to tables of an older SQLite demo database: add the new ones."""
    new = {"security_incidents": [("face_profile_id", "INTEGER REFERENCES face_profiles(id) ON DELETE SET NULL")]}
    with eng.begin() as c:
        for table, cols in new.items():
            have = {r[1] for r in c.exec_driver_sql(f"PRAGMA table_info({table})")}
            for name, ddl in cols:
                if name not in have:
                    c.exec_driver_sql(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")


@contextmanager
def session_scope():
    engine()
    s = _Session()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()


def get_db():
    """FastAPI dependency."""
    engine()
    s: Session = _Session()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()
