"""Step 2: record your own short clips with a webcam, phone or CCTV stream.

Files are named  <scenario>_<camera>_<YYYYMMDD>_<NNN>.mp4  in data/own_clips/ so
the labeler can pre-fill the scenario.

Usage:
    python scripts/record_clips.py --scenario hide_bag --camera cam1_top
    python scripts/record_clips.py --scenario normal_buy --source 1                # second webcam
    python scripts/record_clips.py --scenario pick_putback --source rtsp://user:pass@192.168.1.20:554/stream1
    # Phone as camera: an "IP Webcam" style app gives a URL such as http://192.168.1.5:8080/video

Keys in the window:  r = start/stop recording   q = quit
Each clip should be about 5-15 seconds and show one action.

Aim for (from the project plan): 50-100 clips in total, roughly balanced:
    normal_buy, pick_putback (label "pick"), hide_bag / hide_pocket (label "conceal").
Only film people who have agreed to it (classmates acting it out). See docs/LABELING.md.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import sys

import cv2

from common import OWN_CLIPS, SCENARIOS


def next_path(scenario: str, camera: str):
    day = dt.date.today().strftime("%Y%m%d")
    OWN_CLIPS.mkdir(parents=True, exist_ok=True)
    pat = re.compile(rf"{scenario}_{camera}_{day}_(\d+)\.mp4$")
    nums = [int(m.group(1)) for p in OWN_CLIPS.glob("*.mp4") if (m := pat.match(p.name))]
    return OWN_CLIPS / f"{scenario}_{camera}_{day}_{(max(nums) + 1 if nums else 1):03d}.mp4"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", required=True, choices=SCENARIOS)
    ap.add_argument("--camera", default="cam1", help="short id for the camera position, no spaces")
    ap.add_argument("--source", default="0", help="webcam index (0, 1, ...) or a stream URL")
    ap.add_argument("--fps", type=float, default=0, help="force FPS if the camera reports 0")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9-]+(_[A-Za-z0-9-]+)*", args.camera):
        sys.exit("--camera may contain only letters, digits, - and _")

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit(f"could not open video source {args.source}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    fps = args.fps or cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 1 or fps > 120:
        fps = 25.0

    writer, out_path, frames = None, None, 0
    print("r = start/stop recording, q = quit")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("stream ended or frame read failed")
            break
        view = frame.copy()
        if writer is not None:
            writer.write(frame)
            frames += 1
            cv2.circle(view, (30, 30), 12, (0, 0, 255), -1)
            cv2.putText(view, f"REC {frames / fps:4.1f}s  {out_path.name}", (50, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            cv2.putText(view, f"{args.scenario} | r: record  q: quit", (20, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("DrishtiCart recorder", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("r"):
            if writer is None:
                out_path = next_path(args.scenario, args.camera)
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                frames = 0
            else:
                writer.release()
                print(f"saved {out_path} ({frames / fps:.1f}s)")
                writer = None
        elif key == ord("q"):
            break

    if writer is not None:
        writer.release()
        print(f"saved {out_path} ({frames / fps:.1f}s)")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
