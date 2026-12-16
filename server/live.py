"""Production entry point for a hosted store: API + staff app, plus the store itself.

    python -m server.live --host 0.0.0.0 --port 7860

What runs in this one process:

* the FastAPI server and the built staff app / website (web/out), as `python -m server.serve`;
* on a fresh database: the store, staff accounts (STAFF_PINS) and HISTORY_DAYS of trading
  history (server/history.py);
* LIVE_CAMERAS=full|event|off: an edge node with seven simulated CCTV cameras running the real edge
  pipeline (pose -> ST-GCN -> 10 s ring buffer -> signed webhook + clip upload) against this
  API, because a cloud host has no cameras attached;
* LIVE_STORE=1: the shop floor. Customers come in, shop, and pay at the two tills through
  the real POS endpoints' rules; now and then one conceals or damages an item. A till is held
  when the customer has an open alert, and stays held until staff decide in the app. If no
  one has looked at an alert after SHIFT_REVIEW_MIN minutes, the store's shift lead reviews it
  (logged under their own account in the audit trail), so the store keeps moving when nobody
  is signed in.

Everything the cameras and shoppers do here is simulated; the README says so.
"""
import argparse
import logging
import os
import threading
import time
from datetime import timedelta

# Small hosts give a fraction of one CPU but show every core of the machine: BLAS/OpenMP
# thread pools sized to those cores thrash the CPU quota (one ST-GCN window took 6-8 s on
# Render's 0.1 CPU instead of ~10 ms). Must be set before NumPy/OpenCV load.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import sqlalchemy as sa

log = logging.getLogger("live")


def _env_bool(name, default):
    v = os.environ.get(name)
    return default if v is None else v.strip().lower() in ("1", "true", "yes", "on")


class Staff:
    def __init__(self, u):
        self.id, self.username, self.role = u.id, u.username, u.role


class StoreFloor(threading.Thread):
    """Shoppers, tills and the shift lead of the hosted store."""

    SCENARIOS = (("normal", 0.45), ("hard_negative", 0.15), ("conceal", 0.28), ("damage", 0.12))

    def __init__(self, bus, director=None, seed=None, every=(60, 150), visit_every=(90, 240), review_min=20.0,
                 max_open=4):
        super().__init__(daemon=True, name="store-floor")
        self.bus, self.director = bus, director
        self.rng = np.random.default_rng(seed)
        self.every, self.visit_every, self.review_min, self.max_open = every, visit_every, review_min, max_open
        self.stop_flag = threading.Event()
        self.queue = []            # (due_ts, customer_code, tries) customers walking to a till
        self.held = {}             # customer_code -> till code, waiting for a staff decision
        now = time.time()
        self.next_scene = now + 20
        self.next_visit = now + 30
        self.next_review = now + 30

    # ------------------------------------------------------------ helpers
    def _staff(self, db, username):
        from .models import User
        return Staff(db.scalar(sa.select(User).where(User.username == username)))

    def _free_till(self, db):
        from .models import PosTerminal
        free = [t for t in db.scalars(sa.select(PosTerminal).order_by(PosTerminal.code)) if t.state != "LOCKED"
                and t.code not in self.held.values()]
        return free[int(self.rng.integers(len(free)))] if free else None

    def _cashier_for(self, till_code):
        return "cashier" if till_code.endswith("1") else "cashier2"

    def _checkout(self, db, svc, till, code, cashier, allow_unscanned=True):
        cart = svc.cart_for(db, svc.customer_by_code(db, code))
        lines = [{"sku": c["sku"], "qty": 1} for c in cart if c.get("sku")]
        if not lines:     # walked in, bought something off-camera (counter items)
            from .models import Product
            prods = list(db.scalars(sa.select(Product).where(Product.category.in_(("Grocery", "Snacks", "Dairy")))))
            lines = [{"sku": prods[int(self.rng.integers(len(prods)))].sku, "qty": 1}]
        missing = allow_unscanned and len(lines) > 1 and self.rng.random() < 0.08
        if missing:
            lines = lines[:-1]
        return svc.checkout(db, self.bus, till, code, lines, cashier, accept_missing=missing)

    # ------------------------------------------------------------ one customer at a till
    def till(self, code):
        from . import db as dbm
        from . import services as svc
        with dbm.session_scope() as db:
            t = self._free_till(db)
            if t is None:
                return False
            cashier = self._staff(db, self._cashier_for(t.code))
            r = svc.check_flag(db, self.bus, t.code, code, cashier)
            if r["locked"]:
                self.held[code] = t.code
                log.info("till %s held for %s pending staff review", t.code, code)
                return True
            self._checkout(db, svc, t.code, code, cashier)
            return True

    def walk_in_visit(self):
        """An ordinary customer the cameras only see at the gate."""
        from . import db as dbm
        from . import services as svc
        from .models import Product
        with dbm.session_scope() as db:
            code = f"C-{int(self.rng.integers(3000, 9999))}"
            if self._free_till(db) is None:
                return
            svc.checkin(db, self.bus, code, "CAM-G-ENTRY")
            prods = list(db.scalars(sa.select(Product)))
            for _ in range(int(self.rng.integers(1, 6))):
                p = prods[int(self.rng.integers(len(prods)))]
                svc.cart_event(db, self.bus, "pick", customer_code=code, sku=p.sku,
                               camera_code="CAM-G-GROCERY" if p.category not in ("Apparel", "Electronics") else
                               ("CAM-1-APPAREL" if p.category == "Apparel" else "CAM-1-ELECTRO"))
        self.till(code)

    def follow_up_holds(self):
        """A held customer pays once staff released the till (clear / paid / surrendered)."""
        from . import db as dbm
        from . import services as svc
        from .models import PosLock
        for code, till in list(self.held.items()):
            with dbm.session_scope() as db:
                cust = svc.customer_by_code(db, code)
                still = db.scalar(sa.select(sa.func.count()).where(PosLock.customer_id == cust.id,
                                                                   PosLock.is_locked.is_(True)))
                if still:
                    continue
                flag, _ = svc.get_flag(db, self.bus, cust)
                del self.held[code]
                if flag:      # supervisor overrode the till but the incident is still open: customer waits
                    continue
                try:
                    self._checkout(db, svc, till, code, self._staff(db, self._cashier_for(till)), allow_unscanned=False)
                except Exception as e:
                    log.info("follow-up checkout for %s skipped: %s", code, e)

    def shift_lead_review(self):
        """Alerts nobody looked at for review_min minutes get the shift lead's decision."""
        from . import db as dbm
        from . import services as svc
        from .models import SecurityIncident, utcnow
        with dbm.session_scope() as db:
            lead = self._staff(db, "shiftlead")
            cut = utcnow() - timedelta(minutes=self.review_min)
            for inc in db.scalars(sa.select(SecurityIncident).where(SecurityIncident.status == "OPEN",
                                                                    SecurityIncident.event_at < cut)):
                if inc.behavior_type == "UNSCANNED":
                    act, note = str(self.rng.choice(["paid", "clear"])), "Checked with the cashier: settled at the counter."
                elif inc.customer_id is None:
                    act, note = "clear", "Checked the clip: normal shopper, false alarm."
                elif inc.behavior_type == "DAMAGE":
                    act = str(self.rng.choice(["paid", "clear"]))
                    note = "Paid for the damaged item." if act == "paid" else "Checked the clip: folding it back, no damage."
                else:
                    act = str(self.rng.choice(["surrendered", "paid", "clear"], p=[0.45, 0.2, 0.35]))
                    note = {"surrendered": "Item handed back at the counter.", "paid": "Customer paid for the item.",
                            "clear": "Checked the clip: their own phone, nothing taken."}[act]
                svc.resolve_incident(db, self.bus, inc.id, act, lead, note)
                log.info("shift lead %s incident %s", act, inc.id)
            # escalations are for the owner; after 2 hours the shift lead closes them as handled
            for inc in db.scalars(sa.select(SecurityIncident).where(
                    SecurityIncident.status == "ESCALATED", SecurityIncident.event_at < utcnow() - timedelta(hours=2))):
                svc.resolve_incident(db, self.bus, inc.id, "clear", lead, "Escalation handled by the owner offline.")

    def open_count(self):
        from . import db as dbm
        from .models import SecurityIncident
        with dbm.session_scope() as db:
            return db.scalar(sa.select(sa.func.count()).where(SecurityIncident.status.in_(("OPEN", "ESCALATED"))))

    # ------------------------------------------------------------ loop
    def step(self, now):
        if self.director and now >= self.next_scene:
            self.next_scene = now + float(self.rng.uniform(*self.every))
            names, p = zip(*self.SCENARIOS)
            kind = str(self.rng.choice(names, p=p))
            if kind in ("conceal", "damage") and self.open_count() >= self.max_open:
                kind = "normal"
            d = self.director.scenario(kind)
            self.queue.append((now + d["action_at_s"] + 30, d["customer_code"], 0))
            log.info("scenario %s for %s on %s", kind, d["customer_code"], d["camera"])
        if now >= self.next_visit:
            self.next_visit = now + float(self.rng.uniform(*self.visit_every))
            self.walk_in_visit()
        for item in [q for q in self.queue if q[0] <= now]:
            self.queue.remove(item)
            due, code, tries = item
            if not self.till(code) and tries < 20:
                self.queue.append((now + 30, code, tries + 1))
        if now >= self.next_review:
            self.next_review = now + 30
            self.follow_up_holds()
            self.shift_lead_review()

    def run(self):
        while not self.stop_flag.is_set():
            try:
                self.step(time.time())
            except Exception:
                log.exception("store floor step failed")
            self.stop_flag.wait(2.0)


def prepare(cfg, bus):
    """Store + staff, live-camera tuning, and the store's recent history (or the gap since the last activity)."""
    from datetime import datetime, timezone

    from . import db as dbm
    from .history import backfill
    from .models import PosTransaction, Store, StoreSetting
    from .seed import ensure_cameras, seed
    with dbm.session_scope() as s:
        seed(s)
    if camera_mode() != "off":
        with dbm.session_scope() as s:
            if n := ensure_cameras(s):
                log.info("added %d new simulated cameras", n)
        # Tuned on the simulated cameras: background shoppers score up to ~0.92 on the synthetic-trained
        # ST-GCN when every frame is classified (full). Event mode only classifies while a scripted customer
        # is in view, so it can keep a lower bar. Only set once; an admin's later change in Settings wins.
        th = 0.93 if camera_mode() == "full" else 0.85
        with dbm.session_scope() as s:
            st = s.scalar(sa.select(Store))
            # The hosted store is simulated (no real people), so face recognition is on there to show it;
            # a real store starts with it off until an admin confirms the consent notice.
            for k, v in (("threshold.CONCEALMENT", th), ("threshold.DAMAGE", th),
                         ("face.enabled", int(os.environ.get("LIVE_FACES", "1"))),
                         ("face.signage_confirmed", int(os.environ.get("LIVE_FACES", "1")))):
                if s.get(StoreSetting, (st.id, k)) is None:
                    s.add(StoreSetting(store_id=st.id, key=k, value=v))
    days = int(os.environ.get("HISTORY_DAYS", "7"))
    if days <= 0:
        return
    t = time.time()
    with dbm.session_scope() as s:
        n = backfill(s, bus, cfg.media_dir, days=days)
    if n is None:       # existing store: fill the time the server was asleep
        with dbm.session_scope() as s:
            last = s.scalar(sa.select(sa.func.max(PosTransaction.created_at)))
        now = datetime.now(timezone.utc)
        if last is not None and now - last > timedelta(hours=1):
            with dbm.session_scope() as s:
                n = backfill(s, bus, cfg.media_dir, since=max(last, now - timedelta(days=days)) + timedelta(minutes=5),
                             until=now)
    if n:
        log.info("store history written in %.0f s: %s", time.time() - t, n)


def camera_mode():
    """LIVE_CAMERAS: full (every frame, like an edge box per camera), event (full rate only while a scripted
    customer is in view, 1 fps snapshots otherwise: fits a 0.1-CPU free server), off."""
    v = os.environ.get("LIVE_CAMERAS", "full").strip().lower()
    return {"1": "full", "true": "full", "yes": "full", "0": "off", "false": "off", "no": "off"}.get(v, v)


WALKTHROUGHS = {"conceal": "Staged concealment", "damage": "Staged damage", "normal": "Normal shopper",
                "hard_negative": "Phone to own pocket (should not alert)"}


def add_walkthrough_routes(app, director):
    """Commissioning walk-throughs: an admin stages a scripted customer on the simulated cameras to check the
    whole chain (camera -> ST-GCN -> alert -> clip -> till hold). Only exists when the cameras are simulated."""
    from fastapi import Depends, HTTPException
    from pydantic import BaseModel, Field

    from .security import require

    class WalkIn(BaseModel):
        kind: str
        customer_code: str | None = Field(None, max_length=20)

    def get_walkthroughs(staff=Depends(require("ADMIN"))):
        return {"available": True, "kinds": WALKTHROUGHS, "recent": director.log[-5:]}

    def post_walkthrough(body: WalkIn, staff=Depends(require("ADMIN"))):
        if body.kind not in WALKTHROUGHS:
            raise HTTPException(422, f"kind must be one of {sorted(WALKTHROUGHS)}")
        code = (body.customer_code or "").strip().upper() or None
        return director.scenario(body.kind, code)

    app.add_api_route("/api/system/walkthrough", get_walkthroughs, methods=["GET"], tags=["system"],
                      summary="Commissioning walk-throughs available on the simulated cameras (ADMIN)")
    app.add_api_route("/api/system/walkthrough", post_walkthrough, methods=["POST"], tags=["system"],
                      summary="Stage a scripted customer on the simulated cameras (ADMIN)")
    # API routes must come before the static site mounted at /
    routes = app.router.routes
    for _ in range(2):
        routes.insert(0, routes.pop())


def add_journey_routes(app, director):
    """GET /api/sim/journeys: the simulated shoppers' paths across the cameras (mall corridor -> entrance ->
    aisles -> till -> out), so staff can follow one person from camera to camera. The same track id on every
    camera stands in for cross-camera re-identification (with real cameras that needs face / appearance
    matching, see docs: limitations)."""
    from fastapi import Depends, Query

    from .security import current_staff

    def journeys(since: float = Query(None), staff=Depends(current_staff)):
        now = time.time()
        t0 = now - 600 if since is None else since
        out = []
        for j in list(director.journey_log):
            if j["end"] < t0 or not j["path"]:
                continue
            out.append({"track_id": j["track_id"], "customer_code": j["customer_code"], "identity": j["identity"],
                        "start": round(j["path"][0][1], 2), "end": round(j["end"], 2),
                        "path": [{"camera": c, "t0": a, "t1": b} for c, a, b in j["path"]]})
        return {"now": round(now, 3), "journeys": sorted(out, key=lambda j: j["start"])}

    app.add_api_route("/api/sim/journeys", journeys, methods=["GET"], tags=["cameras"],
                      summary="Simulated shoppers' paths across the cameras (follow a customer)")
    routes = app.router.routes
    routes.insert(0, routes.pop())


def add_motion_routes(app, director):
    """GET /api/cameras/{code}/motion: the simulated shoppers of one camera as motion tracks, so the staff app
    can draw the camera as a 3D store at the screen's frame rate (web/src/lib/sim3d/). The server only samples
    each shopper's movement once (a few ms); the browser does all the drawing. Only exists when the cameras
    are simulated: a real camera's picture is the real picture."""
    from fastapi import Depends, HTTPException, Query

    from .security import current_staff

    def motion(code: str, start: float = Query(None, alias="from"), end: float = Query(None, alias="to"),
               have: str = Query("", max_length=4000), staff=Depends(current_staff)):
        cam = director.cams.get(code)
        if cam is None:
            raise HTTPException(404, "not a simulated camera")
        now = time.time()
        t0 = now - 2 if start is None else start
        t1 = now + 8 if end is None else end
        if t1 < t0 or t1 - t0 > 600:
            raise HTTPException(422, "from/to must span 0-600 s")
        return {"camera": code, "kind": cam.kind, "now": round(now, 3), "w": 640, "h": 360,
                "actors": cam.motion(t0, t1, set(filter(None, have.split(","))))}

    app.add_api_route("/api/cameras/{code}/motion", motion, methods=["GET"], tags=["cameras"],
                      summary="Simulated camera: shoppers' motion tracks for the 3D view (from/to: unix seconds)")
    routes = app.router.routes
    routes.insert(0, routes.pop())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "7860")))
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    import uvicorn

    import secrets
    for name in ("TOKEN_SECRET", "EDGE_SECRET"):
        if not os.environ.get(name):
            # the code's defaults are public: a hosted server must never sign tokens with them
            os.environ[name] = secrets.token_urlsafe(32)
            log.warning("%s not set: using a random one for this run (sign-ins end on restart)", name)

    from .config import get_settings
    from .main import create_app

    cfg = get_settings()
    app = create_app()
    bus = app.state.bus
    mode = camera_mode()
    director = None
    if mode != "off":
        import cv2
        cv2.setNumThreads(1)
        from edge.sim import SimCamera, SimDirector
        from edge.worker import SIM_CAMERAS
        director = SimDirector([SimCamera(code, kind, seed=i) for i, (code, kind) in enumerate(SIM_CAMERAS)])
        # Background shoppers only cost 1 fps snapshots in event mode (no classification), and the staff app
        # draws them in 3D in the browser, so the floor can look busy without loading the server.
        director.ambient_gap = (8.0, 20.0) if mode == "event" else (20.0, 45.0)   # mall passers-by
        director.max_ambient = 3 if mode == "event" else 2
        director.journeys = True        # every shopper walks corridor -> entrance -> aisles -> till -> out
        director.journey_gap = (12.0, 28.0) if mode == "event" else (25.0, 50.0)
        director.max_journeys = 7 if mode == "event" else 4
        add_journey_routes(app, director)
        add_walkthrough_routes(app, director)
        add_motion_routes(app, director)

    server = uvicorn.Server(uvicorn.Config(app, host=a.host, port=a.port, log_level="info", access_log=False,
                                           proxy_headers=True, forwarded_allow_ips="*"))
    th = threading.Thread(target=server.run, daemon=True, name="api")
    th.start()
    for _ in range(300):
        if server.started:
            break
        time.sleep(0.1)
    prepare(cfg, bus)          # after the port is open: hosts wait for it, history can take a minute on a small CPU

    node = None
    if director is not None:
        from pathlib import Path

        from edge.worker import build
        # simulated cameras -> the model trained on the simulator's synthetic actions (real-camera model: stgcn.npz)
        model = Path(os.environ.get("STGCN_MODEL", Path(__file__).resolve().parents[1] / "models" / "stgcn_sim.npz"))
        node = build(f"http://127.0.0.1:{a.port}", cfg.edge_secret, os.environ.get("EDGE_NODE", "edge-01"), sim=True,
                     model=str(model), event_driven=mode == "event", director=director)
        node.start()
        log.info("edge node: %d simulated cameras, %s mode, model %s", len(node.workers), mode, model.name)
    floor = None
    if _env_bool("LIVE_STORE", True):
        floor = StoreFloor(bus, director, review_min=float(os.environ.get("SHIFT_REVIEW_MIN", "20")))
        floor.start()
        log.info("store floor running (shift lead reviews alerts left open for %s min)", floor.review_min)
    try:
        while th.is_alive():
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    if node:
        node.stop()
    if floor:
        floor.stop_flag.set()
    server.should_exit = True


if __name__ == "__main__":
    main()
