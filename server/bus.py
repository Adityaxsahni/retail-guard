"""Redis: the fast path of the system.

  rg:flag:<customer_code>     JSON of the active security flag (POS reads this: ~1 ms)
  rg:alerts                   pub/sub channel, fanned out to every dashboard WebSocket
  rg:frames:<camera_code>     Redis Stream of the latest JPEG frames per camera
                              (MAXLEN ~50 = ~5 s at 10 fps): the live camera grid
  rg:camstat:<camera_code>    fps / latency of the edge pipeline (expires after 15 s)
  rg:edge:<node>              edge heartbeat (expires after 15 s)

PostgreSQL stays the source of truth: flags are written to both, and
`warm_flags()` rebuilds the cache from open incidents at start-up. If Redis
is down the POS check falls back to PostgreSQL (slower, still correct).

REDIS_URL=fake uses an in-process fakeredis server (tests, single-process demo).
"""
import json
import logging
import time

log = logging.getLogger("retailguard.bus")

ALERTS = "rg:alerts"
_fake_server = None


def _clients(url):
    import redis
    import redis.asyncio as aredis
    if url == "fake":
        import fakeredis
        global _fake_server
        _fake_server = _fake_server or fakeredis.FakeServer()
        return (fakeredis.FakeRedis(server=_fake_server),
                fakeredis.aioredis.FakeRedis(server=_fake_server))
    return redis.Redis.from_url(url, socket_timeout=2), aredis.Redis.from_url(url)


class Bus:
    def __init__(self, url):
        self.url = url
        self.r, self.ar = _clients(url)
        self.mode = "fakeredis (in-process)" if url == "fake" else "redis"

    @classmethod
    def connect(cls, url, fallback=True):
        bus = cls(url)
        try:
            bus.r.ping()
        except Exception as e:
            if not fallback or url == "fake":
                raise
            log.warning("Redis at %s not reachable (%s): using in-process fakeredis. "
                        "Run `docker compose up -d redis` for the real thing.", url, e)
            bus = cls("fake")
        return bus

    def ping(self):
        t = time.perf_counter()
        self.r.ping()
        return (time.perf_counter() - t) * 1000

    # ---------------------------------------------------------- flags
    def set_flag(self, code, data):
        self.r.set(f"rg:flag:{code}", json.dumps(data, default=str))

    def get_flag(self, code):
        v = self.r.get(f"rg:flag:{code}")
        return json.loads(v) if v else None

    def clear_flag(self, code):
        self.r.delete(f"rg:flag:{code}")

    def clear_all_flags(self):
        for k in self.r.scan_iter("rg:flag:*"):
            self.r.delete(k)

    # ---------------------------------------------------------- alerts
    def publish(self, event, data):
        self.r.publish(ALERTS, json.dumps({"event": event, "data": data, "ts": time.time()}, default=str))

    # ---------------------------------------------------------- frames (video buffer)
    def push_frame(self, camera, jpeg: bytes, ts: float, maxlen: int):
        self.r.xadd(f"rg:frames:{camera}", {"jpg": jpeg, "ts": str(ts)}, maxlen=maxlen, approximate=True)

    def latest_frame(self, camera):
        out = self.r.xrevrange(f"rg:frames:{camera}", count=1)
        if not out:
            return None, None
        _, f = out[0]
        return f[b"jpg"], float(f[b"ts"])

    async def alatest_frame(self, camera):
        out = await self.ar.xrevrange(f"rg:frames:{camera}", count=1)
        if not out:
            return None, None
        _, f = out[0]
        return f[b"jpg"], float(f[b"ts"])

    def frame_buffer_len(self, camera):
        return self.r.xlen(f"rg:frames:{camera}")

    # ---------------------------------------------------------- heartbeats / stats
    def set_camstat(self, camera, stats, ttl=15):
        self.r.set(f"rg:camstat:{camera}", json.dumps(stats), ex=ttl)

    def camstat(self, camera):
        v = self.r.get(f"rg:camstat:{camera}")
        return json.loads(v) if v else None

    def set_edge_hb(self, node, stats, ttl=15):
        self.r.set(f"rg:edge:{node}", json.dumps(stats), ex=ttl)

    def edge_hb(self, node):
        v = self.r.get(f"rg:edge:{node}")
        return json.loads(v) if v else None

    def memory_mb(self):
        try:
            return round(self.r.info("memory").get("used_memory", 0) / 1e6, 1)
        except Exception:
            return None
