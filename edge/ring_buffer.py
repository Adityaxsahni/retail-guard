"""10-second rolling evidence buffer: 5 s before the event + 5 s after.

The camera loop pushes every (already head-blurred) frame into a RingBuffer
that only ever holds the last `pre_s` seconds, so nothing is recorded 24/7.
When the detector fires, a ClipRecorder copies those pre-event frames, keeps
collecting for `post_s` seconds, then encodes one browser-playable MP4
(H.264, yuv420p, faststart) with ffmpeg and hands it to the uploader.
"""
import shutil
import subprocess
import tempfile
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np


def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


class RingBuffer:
    def __init__(self, seconds=5.0, max_frames=400):
        self.seconds = seconds
        self.frames = deque(maxlen=max_frames)      # (ts, frame)

    def push(self, ts, frame):
        self.frames.append((ts, frame))
        while self.frames and self.frames[0][0] < ts - self.seconds - 0.05:
            self.frames.popleft()

    def since(self, ts):
        return [(t, f) for t, f in self.frames if t >= ts]

    def __len__(self):
        return len(self.frames)


class ClipRecorder:
    """One event's clip. feed() every new frame; done when post_s has passed."""

    def __init__(self, event, ring: RingBuffer, pre_s=5.0, post_s=5.0):
        self.event, self.pre_s, self.post_s = event, pre_s, post_s
        self.t_event = event["event_ts"]
        self.frames = ring.since(self.t_event - pre_s)

    def feed(self, ts, frame):
        if ts <= self.t_event + self.post_s:
            self.frames.append((ts, frame))

    def done(self, now):
        return now >= self.t_event + self.post_s

    def encode(self, out_dir=None):
        """-> (mp4 bytes, metadata dict)."""
        if not self.frames:
            raise RuntimeError("no frames")
        ts = np.array([t for t, _ in self.frames])
        dur = max(float(ts[-1] - ts[0]), 1e-3)
        fps = round((len(ts) - 1) / dur, 2) if len(ts) > 1 else 10.0
        h, w = self.frames[0][1].shape[:2]
        data, codec, mime = encode_mp4([f for _, f in self.frames], fps, w, h)
        meta = {"mime_type": mime, "codec": codec, "width": w, "height": h, "fps": fps,
                "frame_count": len(self.frames), "duration_s": round(dur + 1 / fps, 2),
                "pre_event_s": round(float(self.t_event - ts[0]), 2),
                "post_event_s": round(float(ts[-1] - self.t_event), 2),
                "started_ts": float(ts[0]), "ended_ts": float(ts[-1]), "faces_blurred": True}
        return data, meta


def encode_mp4(frames, fps, w, h):
    ff = find_ffmpeg()
    if ff:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "clip.mp4"
            cmd = [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                   "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-threads", "1",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
            p = subprocess.run(cmd, input=b"".join(np.ascontiguousarray(f).tobytes() for f in frames),
                               capture_output=True)
            if p.returncode == 0 and out.is_file():
                return out.read_bytes(), "h264", "video/mp4"
    # fallback: VP8 WebM through OpenCV (browsers play it; no ffmpeg needed)
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "clip.webm"
        vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"VP80"), fps, (w, h))
        for f in frames:
            vw.write(f)
        vw.release()
        return out.read_bytes(), "vp8", "video/webm"


def blur_heads(frame, people, min_conf=0.2):
    """Privacy at the source: blur every head before a frame leaves the edge.
    Head box from nose/eyes/ears; when those are missing, the top of the person box."""
    H, W = frame.shape[:2]
    for p in people:
        k = p.kpts
        pts = k[:5][k[:5, 2] >= min_conf, :2]
        sh = k[[5, 6]][k[[5, 6], 2] >= min_conf, :2]
        if len(pts):
            cx, cy = pts.mean(0)
            span = np.ptp(pts[:, 0]) if len(pts) > 1 else 0
            r = max(span * 1.3, (np.linalg.norm(sh[0] - sh[1]) * 0.7 if len(sh) == 2 else 0),
                    (p.box[3] - p.box[1]) * 0.11 if p.box is not None else 12, 6)
        elif p.box is not None:
            x1, y1, x2, y2 = p.box
            cx, cy, r = (x1 + x2) / 2, y1 + (y2 - y1) * 0.09, max((x2 - x1) * 0.35, 10)
        else:
            continue
        x1, y1 = int(max(0, cx - r)), int(max(0, cy - r * 1.25))
        x2, y2 = int(min(W, cx + r)), int(min(H, cy + r))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        roi = frame[y1:y2, x1:x2]
        small = cv2.resize(roi, (max(1, (x2 - x1) // 8), max(1, (y2 - y1) // 8)), interpolation=cv2.INTER_AREA)
        frame[y1:y2, x1:x2] = cv2.GaussianBlur(cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST),
                                               (0, 0), 3)
    return frame
