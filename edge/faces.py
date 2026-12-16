"""Face recognition at the edge: a face becomes 128 numbers before anything leaves the box.

Runs only when the store turned it on (Settings -> Face recognition, which
needs the consent notice confirmed first) and the heartbeat says so.

Per tracked person, on the UNBLURRED frame and before the heads are blurred:
  1. look for a face in the top of the person box (OpenCV YuNet detector),
  2. align it and turn it into a 128-d embedding (OpenCV SFace recogniser),
  3. after `samples` good looks (default 3), send the mean embedding with the
     track id to the store server (POST /api/edge/faces). The server matches it
     against its visitor profiles and answers with a visitor code.
The face crop is thrown away at once. Frames that leave the box keep their
heads blurred, as before.

Models (OpenCV Zoo, Apache-2.0), ~39 MB, downloaded once:
    python -m edge.faces download          # -> models/faces/
Both run on a CPU through cv2.dnn (no PyTorch): ~3 ms YuNet on a head crop,
~15 ms SFace per face on a laptop core.

SimFaces is the simulator's stand-in (cartoon heads have no real face): every
simulated shopper has a fixed identity vector and each look adds noise, so
matching, repeat visits and the watchlist behave like the real thing.
"""
import argparse
import base64
import hashlib
import logging
import time
import urllib.request
from pathlib import Path

import numpy as np

log = logging.getLogger("edge.faces")
ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "faces"
MODELS = {
    "face_detection_yunet_2023mar.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/"
        "face_detection_yunet_2023mar.onnx", "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "face_recognition_sface_2021dec.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/"
        "face_recognition_sface_2021dec.onnx", "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
}


def download(out_dir=MODEL_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (url, sha) in MODELS.items():
        p = out_dir / name
        if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == sha:
            print(f"ok      {p}")
            continue
        print(f"get     {url}")
        data = urllib.request.urlopen(url, timeout=120).read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise SystemExit(f"checksum mismatch for {name}: not saved")
        p.write_bytes(data)
        print(f"saved   {p} ({len(data) // 1024} KB)")


class FaceEngine:
    """OpenCV YuNet (detect) + SFace (embed)."""
    model = "sface-2021dec"

    def __init__(self, model_dir=MODEL_DIR, min_score=0.85, min_face_px=28):
        import cv2
        d = Path(model_dir)
        det, rec = d / "face_detection_yunet_2023mar.onnx", d / "face_recognition_sface_2021dec.onnx"
        if not det.is_file() or not rec.is_file():
            raise FileNotFoundError(f"face models missing in {d}: run python -m edge.faces download")
        self.cv2 = cv2
        self.det = cv2.FaceDetectorYN.create(str(det), "", (320, 320), min_score, 0.3, 5)
        self.rec = cv2.FaceRecognizerSF.create(str(rec), "")
        self.min_face_px = min_face_px

    def embed(self, img, person):
        """-> (128-d unit vector, quality) or None. Looks only in the top 45% of the person box."""
        if person.box is None:
            return None
        H, W = img.shape[:2]
        x1, y1, x2, y2 = person.box
        w, h = x2 - x1, y2 - y1
        cx1, cy1 = int(max(0, x1 - 0.1 * w)), int(max(0, y1 - 0.05 * h))
        cx2, cy2 = int(min(W, x2 + 0.1 * w)), int(min(H, y1 + 0.45 * h))
        if cx2 - cx1 < self.min_face_px or cy2 - cy1 < self.min_face_px:
            return None
        crop = img[cy1:cy2, cx1:cx2]
        self.det.setInputSize((crop.shape[1], crop.shape[0]))
        _, faces = self.det.detect(crop)
        if faces is None or not len(faces):
            return None
        f = max(faces, key=lambda r: r[14])
        if min(f[2], f[3]) < self.min_face_px:
            return None
        aligned = self.rec.alignCrop(crop, f)
        v = self.rec.feature(aligned).reshape(-1).astype(np.float32)
        del aligned, crop                       # the face picture is never kept
        return v / max(float(np.linalg.norm(v)), 1e-6), float(f[14])


class SimFaces:
    """Simulator stand-in: identity vector of the simulated shopper + noise per look."""
    model = "sim-face-128"

    def __init__(self, cameras, dim=128, noise=0.55, p_visible=0.6, seed=3):
        self.cams = cameras                     # {code: SimCamera}, which know each track's identity
        self.dim, self.noise, self.p_visible = dim, noise, p_visible
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def identity_vector(identity, dim=128):
        v = np.random.default_rng(10_000 + int(identity)).normal(size=dim).astype(np.float32)
        return v / np.linalg.norm(v)

    def embed(self, img, person, camera_code=None):
        cam = self.cams.get(camera_code)
        ident = cam.identities.get(person.track_id) if cam is not None else None
        if ident is None or self.rng.random() > self.p_visible:   # turned away / too far
            return None
        v = self.identity_vector(ident, self.dim) + self.rng.normal(0, self.noise / np.sqrt(self.dim), self.dim)
        v = v.astype(np.float32)
        return v / np.linalg.norm(v), float(self.rng.uniform(0.8, 0.99))


class FaceTracker:
    """Per camera: collects `samples` looks per track, sends one mean embedding, remembers the answer
    (visitor code, watch flag) for the overlay. Rate-limited per track so it stays cheap."""

    def __init__(self, engine, send, camera_code, samples=3, every_s=0.35, give_up_s=20.0):
        self.engine, self.send, self.code = engine, send, camera_code
        self.samples, self.every_s, self.give_up_s = samples, every_s, give_up_s
        self.looks = {}      # track -> [vectors]
        self.first = {}      # track -> first try ts
        self.last_try = {}
        self.result = {}     # track -> server answer
        self.pending = set()
        self.timings = []

    def update(self, ts, img, people):
        live = {p.track_id for p in people}
        for d in (self.looks, self.first, self.last_try, self.result):
            for t in [t for t in d if t not in live and ts - self.last_try.get(t, ts) > 10]:
                d.pop(t, None)
        for p in people:
            t = p.track_id
            if t < 0 or t in self.result or t in self.pending:
                continue
            self.first.setdefault(t, ts)
            if ts - self.first[t] > self.give_up_s or ts - self.last_try.get(t, 0) < self.every_s:
                continue
            self.last_try[t] = ts
            t0 = time.perf_counter()
            got = (self.engine.embed(img, p, self.code) if isinstance(self.engine, SimFaces)
                   else self.engine.embed(img, p))
            self.timings = (self.timings + [(time.perf_counter() - t0) * 1000])[-50:]
            if got is None:
                continue
            self.looks.setdefault(t, []).append(got[0])
            if len(self.looks[t]) >= self.samples:
                v = np.mean(self.looks.pop(t), 0)
                v = (v / max(float(np.linalg.norm(v)), 1e-6)).astype(np.float32)
                self.pending.add(t)
                self.send({"camera_code": self.code, "track_id": int(t), "model": self.engine.model,
                           "embedding": base64.b64encode(v.tobytes()).decode(), "quality": round(got[1], 3)},
                          lambda ans, t=t: self._answer(t, ans))

    def _answer(self, t, ans):
        self.pending.discard(t)
        if ans and ans.get("enabled", True) and ans.get("visitor_code"):
            self.result[t] = ans
        else:                                   # failed or switched off: start again after a pause
            self.first.pop(t, None)
            self.last_try[t] = time.time() + 5

    def tags(self):
        return {t: {"visitor": a["visitor_code"], "watch": bool(a.get("watch"))} for t, a in self.result.items()}

    def latency_ms(self):
        return round(float(np.mean(self.timings)), 2) if self.timings else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["download"])
    ap.add_argument("--out", default=str(MODEL_DIR))
    a = ap.parse_args(argv)
    if a.cmd == "download":
        download(a.out)


if __name__ == "__main__":
    main()
