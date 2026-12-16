import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture()
def api(tmp_path, monkeypatch):
    """A fresh app on SQLite (or $TEST_DATABASE_URL, e.g. PostgreSQL) + in-process Redis."""
    from server import config, db as dbm, bus as busm
    monkeypatch.delenv("STAFF_PINS", raising=False)
    url = os.environ.get("TEST_DATABASE_URL") or f"sqlite:///{tmp_path / 't.db'}"
    if url.startswith("postgresql"):
        import sqlalchemy as sa
        eng = sa.create_engine(url)
        with eng.begin() as c:
            c.execute(sa.text("DROP SCHEMA public CASCADE; CREATE SCHEMA public;"))
        eng.dispose()
    s = config.Settings()
    s.database_url, s.redis_url, s.media_dir, s.seed_demo = url, "fake", tmp_path / "media", True
    s.frontend_dir = tmp_path / "noweb"
    config.set_settings(s)
    dbm.reset()
    busm._fake_server = None
    from fastapi.testclient import TestClient
    from server.main import create_app
    app = create_app()
    with TestClient(app) as c:
        yield c
    dbm.reset()
    config.set_settings(None)


def login(c, user="supervisor", pin=None):
    pins = {"admin": "1111", "supervisor": "2222", "cashier": "3333"}
    r = c.post("/api/auth/login", json={"username": user, "pin": pin or pins[user]})
    assert r.status_code == 200, r.text
    return {"Authorization": "Bearer " + r.json()["token"]}


@pytest.fixture()
def edge(api):
    from edge.client import EdgeClient
    from server.config import get_settings
    return EdgeClient("http://testserver", get_settings().edge_secret, "edge-test", client=api)
