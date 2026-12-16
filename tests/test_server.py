"""Backend: webhook -> incident -> flag -> POS hold -> staff decision -> unlock."""
import time
import uuid

from conftest import login


def _incident(edge, customer="C-1003", behavior="CONCEALMENT", conf=0.91, camera="CAM-1-APPAREL", track=7, uid=None):
    p = {"event_uid": uid or uuid.uuid4().hex, "camera_code": camera, "behavior_type": behavior, "confidence": conf,
         "event_ts": time.time(), "track_id": track, "model_name": "test"}
    if customer:
        p["customer_code"] = customer
    r = edge.incident(p)
    assert r.status_code in (200, 201), r.text
    return r.json(), p


def test_login_and_roles(api):
    assert api.post("/api/auth/login", json={"username": "cashier", "pin": "0000"}).status_code == 401
    assert api.get("/api/stats").status_code == 401
    cash = login(api, "cashier")
    assert api.get("/api/stats", headers=cash).status_code == 200
    # cashier cannot resolve or override
    assert api.post("/api/incidents/1/resolve", json={"action": "clear"}, headers=cash).status_code == 403
    assert api.put("/api/config/settings", json={"values": {"cooldown_s": 20}}, headers=login(api)).status_code == 403


def test_webhook_signature_required(api, edge):
    body = {"event_uid": "x" * 12, "camera_code": "CAM-1-APPAREL", "behavior_type": "DAMAGE", "confidence": 0.9,
            "event_ts": time.time()}
    assert api.post("/api/incidents", json=body).status_code == 422          # headers missing
    bad = api.post("/api/incidents", json=body, headers={"X-Edge-Node": "n", "X-Edge-Timestamp": str(time.time()),
                                                         "X-Edge-Signature": "0" * 64})
    assert bad.status_code == 401
    stale = edge._headers(b"{}")
    stale["X-Edge-Timestamp"] = str(time.time() - 3600)
    assert api.post("/api/incidents", content=b"{}", headers=stale).status_code == 401


def test_idempotent_webhook(api, edge):
    a, p = _incident(edge, uid="same-event-0001")
    b, _ = _incident(edge, uid="same-event-0001")
    assert a["id"] == b["id"] and a["created"] and not b["created"]


def test_full_hold_and_release_flow(api, edge):
    cash, sup = login(api, "cashier"), login(api, "supervisor")
    # clear customer: POS proceeds
    r = api.post("/api/pos/check-flag", json={"terminal_code": "POS-1", "customer_code": "C-2000"}, headers=cash).json()
    assert r["status"] == "CLEAR" and not r["locked"]
    # edge detects concealment for C-1003
    inc, _ = _incident(edge)
    assert inc["customer_code"] == "C-1003"
    r = api.post("/api/pos/check-flag", json={"terminal_code": "POS-2", "customer_code": "c-1003"}, headers=cash).json()
    assert r["status"] == "FLAGGED" and r["locked"] and r["source"] == "redis"
    assert r["incidents"][0]["id"] == inc["id"]
    # billing refused while locked (interlock)
    co = api.post("/api/pos/checkout", json={"terminal_code": "POS-2", "customer_code": "C-1003",
                                            "lines": [{"sku": "ELE-CABLE-C"}]}, headers=cash)
    assert co.status_code == 423
    # another customer cannot use the locked till
    assert api.post("/api/pos/check-flag", json={"terminal_code": "POS-2", "customer_code": "C-9"},
                    headers=cash).status_code == 423
    term = api.get("/api/pos/terminals/POS-2", headers=cash).json()
    assert term["state"] == "LOCKED" and term["lock"]["incident_id"] == inc["id"]
    # supervisor escalates: hold stays
    r = api.post(f"/api/incidents/{inc['id']}/resolve", json={"action": "escalate"}, headers=sup).json()
    assert r["incident"]["status"] == "ESCALATED" and r["released_locks"] == []
    # item surrendered: resolved, lock released, terminal usable
    r = api.post(f"/api/incidents/{inc['id']}/resolve", json={"action": "surrendered", "note": "scarf handed back"},
                 headers=sup).json()
    assert r["incident"]["resolution"] == "ITEM_SURRENDERED" and len(r["released_locks"]) == 1
    assert api.get("/api/pos/terminals/POS-2", headers=cash).json()["state"] == "SCANNING"
    r = api.post("/api/pos/check-flag", json={"terminal_code": "POS-2", "customer_code": "C-1003"}, headers=cash).json()
    assert r["status"] == "CLEAR"
    co = api.post("/api/pos/checkout", json={"terminal_code": "POS-2", "customer_code": "C-1003",
                                            "lines": [{"sku": "ELE-CABLE-C", "qty": 2}]}, headers=cash)
    assert co.status_code == 200 and co.json()["total"] == 498.0
    # second decision on a resolved incident is refused
    assert api.post(f"/api/incidents/{inc['id']}/resolve", json={"action": "clear"}, headers=sup).status_code == 409
    detail = api.get(f"/api/incidents/{inc['id']}", headers=sup).json()
    actions = [a["action"] for a in detail["audit"]]
    assert actions[:1] == ["incident.created"] and "incident.surrendered" in actions
    assert set(detail["texts"]) == {"en", "hi", "hinglish"}


def test_live_lock_when_customer_already_at_till(api, edge):
    cash = login(api, "cashier")
    api.post("/api/pos/check-flag", json={"terminal_code": "POS-1", "customer_code": "C-55"}, headers=cash)
    _incident(edge, customer="C-55", behavior="DAMAGE", conf=0.8)
    assert api.get("/api/pos/terminals/POS-1", headers=cash).json()["state"] == "LOCKED"


def test_manual_override_and_lock(api, edge):
    cash, sup = login(api, "cashier"), login(api, "supervisor")
    _incident(edge, customer="C-77")
    api.post("/api/pos/check-flag", json={"terminal_code": "POS-1", "customer_code": "C-77"}, headers=cash)
    assert api.post("/api/pos/terminals/POS-1/override", json={"reason": "manager spoke to customer"},
                    headers=cash).status_code == 403
    t = api.post("/api/pos/terminals/POS-1/override", json={"reason": "manager spoke to customer"}, headers=sup).json()
    assert t["state"] == "SCANNING" and t["lock"] is None
    r = api.post("/api/pos/check-flag", json={"terminal_code": "POS-1", "customer_code": "C-77"}, headers=cash).json()
    assert r["status"] == "OVERRIDDEN" and not r["locked"]
    co = api.post("/api/pos/checkout", json={"terminal_code": "POS-1", "customer_code": "C-77",
                                            "lines": [{"sku": "APP-SCARF-01"}]}, headers=cash)
    assert co.status_code == 200
    # incident is still open for review after the override
    assert api.get("/api/stats", headers=sup).json()["open_now"] == 1
    t = api.post("/api/pos/terminals/POS-2/lock", json={"reason": "drawer check"}, headers=sup).json()
    assert t["state"] == "LOCKED"


def test_session_link_by_track_and_cart_check(api, edge):
    cash, sup = login(api, "cashier"), login(api, "supervisor")
    assert edge.checkin("C-300", "CAM-G-ENTRY", track_id=42).status_code == 200
    edge.cart_event(action="pick", track_id=42, sku="ELE-EARBUDS", camera_code="CAM-1-ELECTRO")
    edge.cart_event(action="pick", track_id=42, sku="8901058000290", camera_code="CAM-G-GROCERY")
    edge.cart_event(action="pick", track_id=42, label="good day biscuit", camera_code="CAM-G-GROCERY")
    assert len(api.get("/api/pos/cart/C-300", headers=cash).json()) == 3
    # incident without customer code is linked through the track id
    inc, _ = _incident(edge, customer=None, track=42, camera="CAM-1-ELECTRO")
    assert inc["customer_code"] == "C-300"
    sup_r = api.post(f"/api/incidents/{inc['id']}/resolve", json={"action": "clear"}, headers=sup).json()
    assert sup_r["incident"]["resolution"] == "FALSE_POSITIVE"
    # POS: only 1 of 3 scanned -> 409 with the missing list
    api.post("/api/pos/check-flag", json={"terminal_code": "POS-1", "customer_code": "C-300"}, headers=cash)
    co = api.post("/api/pos/checkout", json={"terminal_code": "POS-1", "customer_code": "C-300",
                                            "lines": [{"sku": "8901058000290"}]}, headers=cash)
    assert co.status_code == 409
    missing = co.json()["detail"]["missing"]
    assert {m["item_name"] for m in missing} == {"Wireless earbuds", "good day biscuit"}
    # NLP name match: the unnamed biscuit matches the Good Day bill line
    earbuds = next(m["id"] for m in missing if m["sku"] == "ELE-EARBUDS")
    co = api.post("/api/pos/checkout", json={"terminal_code": "POS-1", "customer_code": "C-300",
                                            "lines": [{"sku": "8901058000290"}, {"sku": "8901063010185"}],
                                            "returned_item_ids": [earbuds]}, headers=cash)
    assert co.status_code == 200, co.text
    assert co.json()["unscanned_logged"] == 0


def test_unlinked_incident_then_link(api, edge):
    sup, cash = login(api, "supervisor"), login(api, "cashier")
    inc, _ = _incident(edge, customer=None, track=999)
    assert inc["customer_code"] is None
    api.post(f"/api/incidents/{inc['id']}/link", json={"customer_code": "C-404"}, headers=sup)
    r = api.post("/api/pos/check-flag", json={"terminal_code": "POS-1", "customer_code": "C-404"}, headers=cash).json()
    assert r["status"] == "FLAGGED"


def test_clip_upload_and_download(api, edge):
    sup = login(api, "supervisor")
    inc, p = _incident(edge)
    data = b"\x00\x00\x00\x18ftypmp42" + b"0" * 2000
    r = edge.clip(p["event_uid"], data, {"mime_type": "video/mp4", "codec": "h264", "width": 640, "height": 360,
                                         "fps": 10, "frame_count": 100, "duration_s": 10.0, "pre_event_s": 5,
                                         "post_event_s": 5, "faces_blurred": True})
    assert r.status_code == 200, r.text
    d = api.get(f"/api/incidents/{inc['id']}", headers=sup).json()
    assert d["clip"]["status"] == "READY" and d["clip"]["duration_s"] == 10.0 and len(d["clip"]["sha256"]) == 64
    v = api.get(d["clip"]["url"], headers=sup)
    assert v.status_code == 200 and v.content == data
    tok = sup["Authorization"].split()[1]
    assert api.get(d["clip"]["url"] + "?token=" + tok).status_code == 200


def test_frames_heartbeat_health_config(api, edge):
    adm = login(api, "admin")
    jpg = b"\xff\xd8" + b"1" * 100 + b"\xff\xd9"
    assert edge.frame("CAM-G-ENTRY", jpg).status_code == 204
    hb = edge.heartbeat({"node": "edge-test", "version": "t", "cameras": {"CAM-G-ENTRY": {"fps": 9.5, "latency_ms": 40,
                                                                                         "status": "ONLINE"}},
                         "stats": {"cpu": 30}}).json()
    assert hb["settings"]["buffer.pre_s"] == 5.0
    cams = {c["code"]: c for c in api.get("/api/cameras", headers=adm).json()}
    assert cams["CAM-G-ENTRY"]["status"] == "ONLINE" and cams["CAM-G-ENTRY"]["buffered_frames"] == 1
    assert api.get("/api/cameras/CAM-G-ENTRY/snapshot.jpg", headers=adm).content == jpg
    h = api.get("/api/system/health", headers=adm).json()
    assert h["edge_nodes"][0]["online"] and h["redis"]["ok"]
    r = api.put("/api/config/settings", json={"values": {"threshold.DAMAGE": 0.8, "lock_on": ["CONCEALMENT"]}},
                headers=adm)
    assert r.status_code == 200 and r.json()["threshold.DAMAGE"] == 0.8
    assert api.put("/api/config/settings", json={"values": {"buffer.pre_s": 100}}, headers=adm).status_code == 422
    assert edge.heartbeat({"node": "edge-test"}).json()["settings_version"] != hb["settings_version"]
    r = api.patch("/api/config/cameras/1", json={"section": "Main gate"}, headers=adm)
    assert r.json()["section"] == "Main gate"


def test_lock_policy_setting(api, edge):
    adm, cash = login(api, "admin"), login(api, "cashier")
    api.put("/api/config/settings", json={"values": {"lock_on": ["CONCEALMENT"]}}, headers=adm)
    _incident(edge, customer="C-12", behavior="DAMAGE")
    r = api.post("/api/pos/check-flag", json={"terminal_code": "POS-1", "customer_code": "C-12"}, headers=cash).json()
    assert r["status"] == "CLEAR"


def test_redis_down_falls_back_to_postgres(api, edge):
    cash = login(api, "cashier")
    _incident(edge, customer="C-88")
    bus = api.app.state.bus

    def boom(*a, **k):
        raise ConnectionError("redis down")
    bus.get_flag = boom
    r = api.post("/api/pos/check-flag", json={"terminal_code": "POS-1", "customer_code": "C-88"}, headers=cash).json()
    assert r["status"] == "FLAGGED" and r["source"] == "postgres"


def test_search_and_filters(api, edge):
    sup = login(api, "supervisor")
    _incident(edge, customer="C-1", behavior="CONCEALMENT", camera="CAM-1-APPAREL")
    _incident(edge, customer="C-2", behavior="DAMAGE", camera="CAM-1-APPAREL")
    _incident(edge, customer="C-3", behavior="CONCEALMENT", camera="CAM-G-GROCERY")
    r = api.get("/api/search", params={"q": "open concealment alerts on floor 1 today"}, headers=sup).json()
    assert r["count"] == 1
    r = api.get("/api/search", params={"q": "kitne tearing alerts aaj"}, headers=sup).json()
    assert r["count"] == 1 and "damage" in r["understood"]
    r = api.get("/api/incidents", params={"floor": "1"}, headers=sup).json()
    assert r["total"] == 2
    r = api.get("/api/incidents", params={"behavior": "CONCEALMENT", "customer": "c-3"}, headers=sup).json()
    assert r["total"] == 1 and r["incidents"][0]["camera"]["section"] == "Grocery"


def test_websocket_pushes_alerts(api, edge):
    tok = login(api)["Authorization"].split()[1]
    with api.websocket_connect(f"/ws/alerts?token={tok}") as ws:
        assert ws.receive_json()["event"] == "hello"
        _incident(edge, customer="C-5")
        msg = ws.receive_json()
        while msg["event"] != "incident.created":
            msg = ws.receive_json()
        assert msg["data"]["customer_code"] == "C-5"


def test_pos_middleware_client(api, edge, tmp_path):
    import httpx
    import pytest as _pt
    from pos.interlock import OnHold, PosInterlock
    till = PosInterlock("http://testserver", "POS-1", "cashier", "3333", client=api,
                        offline_log=tmp_path / "unverified.jsonl")
    assert till.before_billing("C-600").status == "CLEAR"

    @till.guard
    def bill(code, lines):
        return till.checkout(code, lines)
    assert bill("C-600", [("ELE-CABLE-C", 1)])["total"] == 249.0
    _incident(edge, customer="C-601")
    d = till.before_billing("C-601")
    assert d.on_hold and d.status == "FLAGGED" and d.incidents
    with _pt.raises(OnHold):
        bill("C-601", [("ELE-CABLE-C", 1)])

    # backend unreachable: fail-open logs an unverified sale, fail-closed holds
    class Down(httpx.BaseTransport):
        def handle_request(self, request):
            raise httpx.ConnectError("down")
    for mode, held in (("open", False), ("closed", True)):
        t2 = PosInterlock("http://x", "POS-2", token="t", fail_mode=mode, offline_log=tmp_path / "u.jsonl",
                          client=httpx.Client(transport=Down(), base_url="http://x"))
        d = t2.before_billing("C-9")
        assert d.status == "UNVERIFIED" and d.on_hold is held
    assert len((tmp_path / "u.jsonl").read_text().splitlines()) == 2


def test_login_is_rate_limited(api):
    for _ in range(5):
        assert api.post("/api/auth/login", json={"username": "admin", "pin": "9999"}).status_code == 401
    r = api.post("/api/auth/login", json={"username": "admin", "pin": "1111"})
    assert r.status_code == 429
    # other users are not affected
    assert api.post("/api/auth/login", json={"username": "cashier", "pin": "3333"}).status_code == 200
