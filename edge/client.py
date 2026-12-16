"""Signed HTTP client the edge worker uses to talk to the backend.

Every request carries X-Edge-Node, X-Edge-Timestamp and
X-Edge-Signature = HMAC-SHA256(EDGE_SECRET, ts + "." + meta + "." + body).
Incident webhooks are retried with back-off; the backend is idempotent on
event_uid, so a retry never makes a second incident.
"""
import json
import logging
import time

import httpx

from server.security import sign

log = logging.getLogger("edge.client")


class EdgeClient:
    def __init__(self, base_url, secret, node, timeout=5.0, transport=None, client=None):
        self.base, self.secret, self.node = base_url.rstrip("/"), secret, node
        self.http = client or httpx.Client(base_url=self.base, timeout=timeout, transport=transport)

    def _headers(self, body: bytes, meta: str = "", ctype="application/json"):
        ts = f"{time.time():.3f}"
        h = {"X-Edge-Node": self.node, "X-Edge-Timestamp": ts, "X-Edge-Signature": sign(body, ts, self.secret, meta),
             "Content-Type": ctype}
        if meta:
            h["X-Edge-Meta"] = meta
        return h

    def _send(self, method, path, body: bytes, meta="", ctype="application/json", retries=0):
        delay = 0.5
        for attempt in range(retries + 1):
            try:
                r = self.http.request(method, path, content=body, headers=self._headers(body, meta, ctype))
                if r.status_code < 500:
                    return r
                log.warning("%s %s -> %s", method, path, r.status_code)
            except httpx.HTTPError as e:
                log.warning("%s %s failed: %s", method, path, e)
                if attempt == retries:
                    raise
            time.sleep(delay)
            delay = min(delay * 2, 8)
        return r

    def post_json(self, path, data, retries=0):
        return self._send("POST", path, json.dumps(data).encode(), retries=retries)

    # convenience wrappers
    def incident(self, payload):
        return self.post_json("/api/incidents", payload, retries=5)

    def clip(self, event_uid, data: bytes, meta: dict):
        return self._send("PUT", f"/api/edge/incidents/{event_uid}/clip", data, json.dumps(meta, separators=(",", ":")),
                          ctype=meta.get("mime_type", "video/mp4"), retries=5)

    def frame(self, camera_code, jpeg: bytes, scene: dict = None):
        """scene: boxes + keypoints of this frame (edge.objects.scene), signed with the frame."""
        meta = json.dumps(scene, separators=(",", ":")) if scene else ""
        return self._send("POST", f"/api/edge/frames/{camera_code}", jpeg, meta, ctype="image/jpeg")

    def face(self, payload):
        """One face embedding (no image) for a person track -> the store's visitor code."""
        return self.post_json("/api/edge/faces", payload, retries=1)

    def heartbeat(self, payload):
        return self.post_json("/api/edge/heartbeat", payload)

    def checkin(self, customer_code, camera_code=None, track_id=None):
        return self.post_json("/api/edge/checkin", {"customer_code": customer_code, "camera_code": camera_code,
                                                    "track_id": track_id}, retries=2)

    def cart_event(self, **kw):
        return self.post_json("/api/edge/cart-events", kw, retries=2)
