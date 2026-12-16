"""Object detection overlay (products, bags, body keypoints) and face recognition (visitor profiles)."""
import base64
import time
from datetime import timedelta

import numpy as np
import pytest

from conftest import login


# ---------------------------------------------------------------- objects + scene
def _person(tid, box, wrists):
    from edge.pose import Person
    k = np.zeros((17, 3), np.float32)
    x1, y1, x2, y2 = box
    k[:, :2] = [(x1 + x2) / 2, (y1 + y2) / 2]
    k[:, 2] = 0.9
    k[11, :2], k[12, :2] = [x1 + 0.4 * (x2 - x1), y1 + 0.55 * (y2 - y1)], [x1 + 0.6 * (x2 - x1), y1 + 0.55 * (y2 - y1)]
    k[9, :2], k[10, :2] = wrists
    return Person(tid, k, np.array(box, np.float32))


def test_associate_held_product_and_carried_bag():
    from edge.objects import Obj, associate, counts, scene
    a = _person(1, (100, 50, 180, 300), [(190, 150), (110, 180)])
    b = _person(2, (300, 50, 380, 300), [(300, 180), (380, 180)])
    prod = Obj("product", np.array([182, 135, 200, 160], np.float32), 0.8, "bottle", 7)
    shelf = Obj("product", np.array([500, 40, 520, 70], np.float32), 0.7, "bottle", 8)
    bag = Obj("bag", np.array([330, 170, 370, 220], np.float32), 0.7, "bag")
    associate([prod, shelf, bag], [a, b])
    assert prod.held_by == 1 and shelf.held_by is None and bag.carried_by == 2
    assert counts([prod, shelf, bag]) == {"products": 2, "bags": 1, "held": 1}
    sc = scene([a, b], [prod, shelf, bag], 640, 360, ts=1.0, tags={1: {"visitor": "V-00001", "watch": True}})
    assert sc["people"][0]["visitor"] == "V-00001" and "visitor" not in sc["people"][1]
    assert all(k is None for k in sc["people"][0]["kpts"][:5])          # no face landmarks leave the box
    assert sc["objects"][0]["held_by"] == 1 and sc["objects"][2]["carried_by"] == 2


def test_simulator_reports_items_in_hand_and_bags():
    from edge.sim import SimCamera, SimDirector
    cams = [SimCamera(c, k, seed=i) for i, (c, k) in enumerate([("CAM-G-ENTRY", "entry"),
                                                                 ("CAM-1-ELECTRO", "electronics"),
                                                                 ("CAM-G-BILLING", "billing")])]
    d = SimDirector(cams, ambient=False)
    t0 = 1_000_000.0
    desc = d.scenario("conceal", start=t0)
    cam = d.cams[desc["camera"]]
    held = []
    for i in range(int((desc["action_at_s"] + 8) * 10)):
        _, people, objs = cam.frame_full(t0 + i / 10)
        held += [o for o in objs if o.label == "product"]
        if people:
            assert cam.identities[people[0].track_id] == d.customer_identity(desc["customer_code"])
    assert held, "the concealed item is drawn in the hand before it disappears"


def test_live_frame_carries_detections(api, edge):
    import cv2
    adm = login(api, "admin")
    jpg = cv2.imencode(".jpg", np.zeros((36, 64, 3), np.uint8))[1].tobytes()
    sc = {"w": 64, "h": 36, "people": [{"id": 3, "score": 0.9, "box": [1, 1, 20, 30], "kpts": [None] * 17}],
          "objects": [{"label": "bag", "name": "bag", "box": [5, 10, 15, 20], "score": 0.7, "carried_by": 3}]}
    assert edge.frame("CAM-G-ENTRY", jpg, sc).status_code == 204
    d = api.get("/api/cameras/CAM-G-ENTRY/detections", headers=adm).json()
    assert d["scene"]["objects"][0]["carried_by"] == 3
    assert api.get(f"/api/cameras/CAM-G-ENTRY/snapshot.jpg?at={d['frame_ts']}", headers=adm).content == jpg
    # tampered metadata is refused (it is signed with the frame)
    h = edge._headers(jpg, '{"w":1}', "image/jpeg")
    h["X-Edge-Meta"] = '{"w":2}'
    assert api.post("/api/edge/frames/CAM-G-ENTRY", content=jpg, headers=h).status_code == 401


# ---------------------------------------------------------------- faces
def _emb(seed, noise=0.0, dim=128):
    from edge.faces import SimFaces
    v = SimFaces.identity_vector(seed, dim)
    if noise:
        v = v + np.random.default_rng(seed + 99).normal(0, noise / np.sqrt(dim), dim).astype(np.float32)
    v = (v / np.linalg.norm(v)).astype(np.float32)
    return base64.b64encode(v.tobytes()).decode()


def _face(edge, seed, track, noise=0.3, camera="CAM-G-ENTRY"):
    r = edge.face({"camera_code": camera, "track_id": track, "embedding": _emb(seed, noise), "model": "sim-face-128"})
    assert r.status_code == 200, r.text
    return r.json()


def _enable(api):
    adm = login(api, "admin")
    r = api.put("/api/config/settings", json={"values": {"face.enabled": 1}}, headers=adm)
    assert r.status_code == 422 and "consent notice" in r.json()["detail"]
    r = api.put("/api/config/settings", json={"values": {"face.signage_confirmed": 1, "face.enabled": 1}}, headers=adm)
    assert r.status_code == 200
    return adm


def test_faces_off_until_consent_notice_confirmed(api, edge):
    assert _face(edge, 1, 10) == {"enabled": False}
    sup = login(api)
    assert api.get("/api/faces", headers=sup).json()["total"] == 0
    _enable(api)
    a = _face(edge, 1, 10)
    assert a["enabled"] and a["new"] and a["visitor_code"].startswith("V-")
    assert api.get("/api/faces", headers=login(api, "cashier")).status_code == 403


def test_match_new_visit_encryption_and_incident_link(api, edge):
    from server import db as dbm
    from server.models import FaceProfile
    _enable(api)
    first = _face(edge, 1, 10)
    again = _face(edge, 1, 11, camera="CAM-1-APPAREL")
    other = _face(edge, 2, 12)
    assert again["visitor_code"] == first["visitor_code"] and not again["new"] and again["similarity"] > 0.5
    assert other["visitor_code"] != first["visitor_code"]
    with dbm.session_scope() as s:
        p = s.query(FaceProfile).filter_by(visitor_code=first["visitor_code"]).one()
        assert p.samples == 2 and p.visit_count == 1
        raw = np.frombuffer(base64.b64decode(_emb(1)), np.float32).tobytes()
        assert raw[:64] not in p.embedding_enc                  # stored encrypted, not as raw floats
        p.last_seen_at = p.last_seen_at - timedelta(hours=2)    # comes back later: a new visit
    assert _face(edge, 1, 13)["visits"] == 2
    # an incident on a recognised track carries the visitor
    r = edge.incident({"event_uid": "f" * 12, "camera_code": "CAM-G-ENTRY", "behavior_type": "CONCEALMENT",
                       "confidence": 0.9, "event_ts": time.time(), "track_id": 13})
    sup = login(api)
    inc = api.get(f"/api/incidents/{r.json()['id']}", headers=sup).json()
    assert inc["visitor_code"] == first["visitor_code"] and inc["visitor"]["visit_count"] == 2
    prof = api.get(f"/api/faces/{first['visitor_code']}", headers=sup).json()
    assert prof["incidents"] == 1 and len(prof["sightings"]) == 3


def test_watchlist_alerts_staff_and_erase(api, edge):
    adm = _enable(api)
    sup = login(api)
    code = _face(edge, 5, 20)["visitor_code"]
    assert api.post(f"/api/faces/{code}/watch", json={"watch": True}, headers=sup).status_code == 422
    r = api.post(f"/api/faces/{code}/watch", json={"watch": True, "reason": "seen hiding earbuds twice"}, headers=sup)
    assert r.json()["watch"] is True
    bus = api.app.state.bus
    ps = bus.r.pubsub()
    ps.subscribe("rg:alerts")
    from server import db as dbm
    from server.models import FaceProfile
    with dbm.session_scope() as s:
        s.query(FaceProfile).filter_by(visitor_code=code).one().last_seen_at -= timedelta(hours=1)
    seen = _face(edge, 5, 21)
    assert seen["watch"] is True
    msgs = [m for m in iter(lambda: ps.get_message(timeout=0.2), None) if m and m["type"] == "message"]
    assert any(b'"face.watch"' in m["data"] for m in msgs)
    # no till hold, no incident from a watchlist match
    assert api.get("/api/incidents", headers=sup).json()["total"] == 0
    assert api.post(f"/api/faces/{code}/erase", json={"reason": "customer asked"}, headers=sup).status_code == 200
    assert api.get(f"/api/faces/{code}", headers=sup).status_code == 404
    acts = [a["action"] for a in api.get("/api/audit", headers=adm).json()]
    assert {"face.watch", "face.erase"} <= set(acts)


def test_retention_purge(api, edge):
    from server import db as dbm, faces
    from server.models import FaceProfile
    _enable(api)
    old = _face(edge, 7, 30)["visitor_code"]
    keep = _face(edge, 8, 31)["visitor_code"]
    with dbm.session_scope() as s:
        s.query(FaceProfile).filter_by(visitor_code=old).one().last_seen_at -= timedelta(days=31)
    with dbm.session_scope() as s:
        assert faces.purge(s) == 1
    codes = [v["visitor_code"] for v in api.get("/api/faces", headers=login(api)).json()["visitors"]]
    assert codes == [keep]


def test_sim_worker_recognises_people_end_to_end(api, edge):
    """Simulated cameras -> SimFaces -> /api/edge/faces -> overlay tags."""
    from edge.faces import FaceTracker, SimFaces
    from edge.sim import SimCamera, SimDirector
    _enable(api)
    cam = SimCamera("CAM-1-ELECTRO", "electronics")
    d = SimDirector([cam], ambient=False)
    t0 = time.time()
    desc = d.scenario("normal", camera_kind="electronics", start=t0)
    ft = FaceTracker(SimFaces({cam.code: cam}, p_visible=1.0), lambda p, cb: cb(edge.face(p).json()), cam.code,
                     every_s=0.0)
    for i in range(80):
        _, people, _ = cam.frame_full(t0 + desc["action_at_s"] + i / 10)
        ft.update(t0 + i / 10, None, people)
    assert ft.tags()[desc["track_id"]]["visitor"].startswith("V-")


@pytest.mark.skipif(not (__import__("edge.faces", fromlist=["MODEL_DIR"]).MODEL_DIR /
                         "face_recognition_sface_2021dec.onnx").is_file(), reason="face models not downloaded")
def test_opencv_face_engine_on_a_real_photo():
    skimage = pytest.importorskip("skimage.data")
    from edge.faces import FaceEngine
    from edge.pose import Person
    img = np.ascontiguousarray(skimage.astronaut()[:, :, ::-1])     # RGB -> BGR, 512x512, one face
    eng = FaceEngine()
    p = Person(1, np.zeros((17, 3), np.float32), np.array([120, 0, 330, 500], np.float32))
    v1, q = eng.embed(img, p)
    v2, _ = eng.embed(np.ascontiguousarray(img[:, ::-1]), Person(1, p.kpts, np.array([182, 0, 392, 500], np.float32)))
    assert v1.shape == (128,) and q > 0.85
    assert float(v1 @ v2) > 0.363                                   # same person, mirrored: still a match


def test_face_key_change_erases_unreadable_profiles_once(api, edge, monkeypatch, caplog):
    from server import db as dbm
    from server import faces
    from server.models import FaceProfile
    _enable(api)
    old = _face(edge, 1, 10)["visitor_code"]
    _face(edge, 2, 11)
    monkeypatch.setenv("FACE_KEY", "a-brand-new-key-for-this-store-0123456789")
    monkeypatch.setattr(faces, "_key", None)
    faces.gallery.reset()
    caplog.clear()
    again = _face(edge, 1, 12)
    assert again["new"] and old                                 # old profile could not be read: a new one
    _face(edge, 3, 13)
    _face(edge, 1, 14)
    msgs = [r.getMessage() for r in caplog.records if "FACE_KEY changed" in r.getMessage()]
    assert len(msgs) == 1 and "erased 2" in msgs[0]
    with dbm.session_scope() as s:
        assert s.query(FaceProfile).count() == 2
    monkeypatch.setattr(faces, "_key", None)
