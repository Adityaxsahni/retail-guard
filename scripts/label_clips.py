"""Step 2: label your own clips as normal / pick / conceal.

Labels go to data/labels/own_clips.csv, one row per labelled segment
(a clip can hold several segments, e.g. a pick and then a conceal).
See docs/LABELING.md for the format and the rules for choosing a label.

Subcommands
    gui       open each unlabelled clip in a player and mark segments with keys
    add       add one row from the command line (works on Colab, no window needed)
    validate  check the CSV for mistakes
    stats     count clips and segments per label

Examples
    python scripts/label_clips.py gui --by PG
    python scripts/label_clips.py add data/own_clips/hide_bag_cam1_20261212_001.mp4 conceal --start 2.5 --end 6 --by PG
    python scripts/label_clips.py add data/own_clips/normal_buy_cam1_20261212_003.mp4 normal      # whole clip
    python scripts/label_clips.py validate
    python scripts/label_clips.py stats

GUI keys
    space play/pause      a / d  back / forward 1 frame     j / l  back / forward 1 second
    [  set segment start   ]  set segment end
    n / p / c  save the segment as normal / pick / conceal (no start/end marked = whole clip)
    u  undo last segment of this clip    s  next clip (skip)    q  save and quit
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import cv2

from common import LABEL_COLUMNS, LABELS, LABELS_CSV, OWN_CLIPS, ROOT, SCENARIOS, VIDEO_EXT, rel


# ---------------------------------------------------------------- CSV helpers
def read_rows(path: Path = LABELS_CSV) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(rows: list[dict], path: Path = LABELS_CSV) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (r["clip_id"], int(r["start_frame"])))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in LABEL_COLUMNS})


def video_info(path: Path) -> tuple[float, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, n


def guess_meta(path: Path) -> tuple[str, str]:
    """Scenario and camera from the recorder's file name, if it follows the pattern."""
    stem = path.stem
    for sc in SCENARIOS:
        if stem.startswith(sc + "_"):
            rest = stem[len(sc) + 1:].split("_")
            cam = "_".join(rest[:-2]) if len(rest) >= 3 else ""
            return sc, cam
    return "", ""


def make_row(path: Path, label: str, start: int, end: int, fps: float, by: str, notes: str = "") -> dict:
    scenario, camera = guess_meta(path)
    return {
        "clip_id": path.stem, "file": rel(path), "label": label,
        "start_frame": start, "end_frame": end, "fps": round(fps, 3),
        "scenario": scenario, "camera": camera, "notes": notes, "labeled_by": by,
    }


# ---------------------------------------------------------------- validation
def validate(rows: list[dict], warnings: list[str] | None = None) -> list[str]:
    """Returns errors. Softer issues go into `warnings` if a list is passed."""
    errors = []
    warnings = warnings if warnings is not None else []
    by_clip: dict[str, list[dict]] = {}
    for i, r in enumerate(rows, start=2):  # line 1 is the header
        where = f"line {i} ({r.get('clip_id')})"
        if r.get("label") not in LABELS:
            errors.append(f"{where}: label '{r.get('label')}' is not one of {LABELS}")
        try:
            s, e = int(r["start_frame"]), int(r["end_frame"])
            if s < 0 or e < s:
                errors.append(f"{where}: bad frame range {s}-{e}")
        except (ValueError, KeyError):
            errors.append(f"{where}: start_frame/end_frame must be whole numbers")
            continue
        f = ROOT / r.get("file", "")
        if not f.exists():
            errors.append(f"{where}: file not found: {r.get('file')}")
        else:
            _, n = video_info(f)
            if n and e >= n:
                errors.append(f"{where}: end_frame {e} is past the last frame {n - 1}")
        by_clip.setdefault(r["clip_id"], []).append(r)

    for cid, segs in by_clip.items():
        segs = sorted(segs, key=lambda r: int(r["start_frame"]))
        for a, b in zip(segs, segs[1:]):
            if int(b["start_frame"]) <= int(a["end_frame"]):
                errors.append(f"{cid}: segments {a['start_frame']}-{a['end_frame']} and "
                              f"{b['start_frame']}-{b['end_frame']} overlap")
        sc = segs[0].get("scenario")
        labels = {s["label"] for s in segs}
        if sc in ("hide_bag", "hide_pocket") and "conceal" not in labels:
            warnings.append(f"{cid}: recorded as {sc} but has no 'conceal' segment yet")
    return errors


# ---------------------------------------------------------------- GUI
def label_gui(clip: Path, by: str) -> tuple[list[dict], bool]:
    """Returns (new rows, quit_requested)."""
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    pos, playing, start, end = 0, False, None, None
    rows: list[dict] = []
    win = "DrishtiCart labeler"

    def read_at(i: int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = cap.read()
        return fr if ok else None

    frame = read_at(0)
    while True:
        if playing:
            ok, nxt = cap.read()
            if ok:
                frame, pos = nxt, min(pos + 1, total - 1)
            else:
                playing = False
        if frame is None:
            print(f"cannot read {clip}")
            break
        view = frame.copy()
        h, w = view.shape[:2]
        # timeline with saved segments and the current mark
        bar_y = h - 20
        cv2.rectangle(view, (0, bar_y), (w, h), (40, 40, 40), -1)
        colors = {"normal": (0, 200, 0), "pick": (0, 200, 255), "conceal": (0, 0, 255)}
        for r in rows:
            x0, x1 = int(int(r["start_frame"]) / total * w), int(int(r["end_frame"]) / total * w)
            cv2.rectangle(view, (x0, bar_y), (max(x1, x0 + 2), h), colors[r["label"]], -1)
        if start is not None:
            x0 = int(start / total * w)
            x1 = int((end if end is not None else pos) / total * w)
            cv2.rectangle(view, (x0, bar_y + 6), (max(x1, x0 + 2), h - 6), (255, 255, 255), -1)
        cv2.line(view, (int(pos / total * w), bar_y - 6), (int(pos / total * w), h), (255, 255, 0), 2)
        info = (f"{clip.name}  frame {pos}/{total - 1}  {pos / fps:5.2f}s  "
                f"mark [{start if start is not None else '-'}, {end if end is not None else '-'}]  "
                f"segments {len(rows)}")
        cv2.putText(view, info, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(view, "[ ] mark  n/p/c save  u undo  s next  q quit", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow(win, view)

        key = cv2.waitKey(int(1000 / fps) if playing else 30) & 0xFF
        jump = None
        if key == ord(" "):
            playing = not playing
        elif key == ord("a"):
            jump = pos - 1
        elif key == ord("d"):
            jump = pos + 1
        elif key == ord("j"):
            jump = pos - int(fps)
        elif key == ord("l"):
            jump = pos + int(fps)
        elif key == ord("["):
            start, end = pos, None
        elif key == ord("]"):
            end = pos
        elif key in (ord("n"), ord("p"), ord("c")):
            label = {"n": "normal", "p": "pick", "c": "conceal"}[chr(key)]
            s = start if start is not None else 0
            e = end if end is not None else (pos if start is not None else total - 1)
            if e < s:
                s, e = e, s
            rows.append(make_row(clip, label, s, e, fps, by))
            print(f"  + {label:<8} frames {s}-{e}  ({s / fps:.2f}s - {e / fps:.2f}s)")
            start = end = None
        elif key == ord("u") and rows:
            print(f"  - removed {rows.pop()['label']}")
        elif key == ord("s"):
            break
        elif key == ord("q"):
            cap.release()
            return rows, True
        if jump is not None:
            playing = False
            pos = max(0, min(total - 1, jump))
            frame = read_at(pos)
    cap.release()
    return rows, False


# ---------------------------------------------------------------- commands
def cmd_gui(args) -> None:
    rows = read_rows()
    done = {r["clip_id"] for r in rows}
    clips = sorted(p for p in Path(args.folder).rglob("*") if p.suffix.lower() in VIDEO_EXT)
    todo = [p for p in clips if args.redo or p.stem not in done]
    print(f"{len(clips)} clips, {len(todo)} to label")
    for clip in todo:
        print(f"\n{clip.name}")
        new, quit_ = label_gui(clip, args.by)
        if new:
            rows = [r for r in rows if r["clip_id"] != clip.stem] + new
            write_rows(rows)  # save after every clip so nothing is lost
        if quit_:
            break
    cv2.destroyAllWindows()
    print(f"saved {LABELS_CSV}")


def cmd_add(args) -> None:
    clip = Path(args.file)
    if not clip.is_absolute():
        clip = (Path.cwd() / clip).resolve()
    if not clip.exists():
        sys.exit(f"not found: {clip}")
    fps, n = video_info(clip)
    s = int(round(args.start * fps)) if args.start is not None else 0
    e = int(round(args.end * fps)) if args.end is not None else max(n - 1, 0)
    e = min(e, max(n - 1, 0))
    rows = read_rows() + [make_row(clip, args.label, s, e, fps, args.by, args.notes)]
    errs = [x for x in validate(rows) if clip.stem in x]
    if errs:
        sys.exit("not saved:\n  " + "\n  ".join(errs))
    write_rows(rows)
    print(f"added {clip.stem}: {args.label} frames {s}-{e}")


def cmd_validate(_args) -> None:
    rows = read_rows()
    warns: list[str] = []
    errs = validate(rows, warns)
    print(f"{len(rows)} rows checked, {len(errs)} errors, {len(warns)} warnings")
    for e in errs:
        print("  ERROR " + e)
    for w in warns:
        print("  warn  " + w)
    unlabeled = [p.name for p in OWN_CLIPS.rglob("*") if p.suffix.lower() in VIDEO_EXT
                 and p.stem not in {r["clip_id"] for r in rows}]
    if unlabeled:
        print(f"  {len(unlabeled)} clips in data/own_clips have no label yet")
    sys.exit(1 if errs else 0)


def cmd_stats(_args) -> None:
    rows = read_rows()
    clips = {r["clip_id"] for r in rows}
    seg = Counter(r["label"] for r in rows)
    secs = Counter()
    for r in rows:
        secs[r["label"]] += (int(r["end_frame"]) - int(r["start_frame"]) + 1) / float(r["fps"] or 25)
    print(f"{len(clips)} labelled clips, {len(rows)} segments")
    for lb in LABELS:
        print(f"  {lb:<8} {seg[lb]:>4} segments  {secs[lb]:7.1f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gui")
    g.add_argument("--folder", default=str(OWN_CLIPS))
    g.add_argument("--by", default="", help="your initials, saved in labeled_by")
    g.add_argument("--redo", action="store_true", help="also open clips that already have labels")
    a = sub.add_parser("add")
    a.add_argument("file")
    a.add_argument("label", choices=LABELS)
    a.add_argument("--start", type=float, help="seconds; omit for the whole clip")
    a.add_argument("--end", type=float, help="seconds; omit for the end of the clip")
    a.add_argument("--by", default="")
    a.add_argument("--notes", default="")
    sub.add_parser("validate")
    sub.add_parser("stats")
    args = ap.parse_args()
    {"gui": cmd_gui, "add": cmd_add, "validate": cmd_validate, "stats": cmd_stats}[args.cmd](args)


if __name__ == "__main__":
    main()
