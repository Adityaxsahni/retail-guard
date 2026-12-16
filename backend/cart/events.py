"""Read what Steps 4 and 5 wrote for one video.

Input folder = the --out folder of `python -m cv.action.live` (best: events from
both steps, people.csv for linking bills) or of `python -m cv.deep.track`
(Step 4 events only, no people.csv: bills then need a customer column).
"""
import csv
import json
from pathlib import Path


def _num(v, cast=float, default=None):
    try:
        return cast(v) if v not in ("", None) else default
    except ValueError:
        return default


def load_events(folder):
    """-> list of dicts: t, source (step4 / step5), type (pick / putback / conceal),
    customer, product (track id or None), label (camera label), p (Step 5 probability)."""
    path = Path(folder) / "events.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found: run python -m cv.action.live (or cv.deep.track) first")
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out.append({
                "t": float(r["t"]),
                "source": r.get("source") or "step4",       # cv.deep.track files from before Step 6
                "type": r["type"],
                "customer": int(float(r["person"])),
                "product": _num(r.get("product"), lambda x: int(float(x))),
                "label": (r.get("label") or ("product" if (r.get("source") or "step4") == "step4" else "")).strip(),
                "p": _num(r.get("p")),
            })
    out.sort(key=lambda e: (e["t"], e["source"] != "step4"))
    return out


def load_people(folder):
    """-> {customer: [(t, x1, y1, x2, y2), ...]} or {} if people.csv is missing."""
    path = Path(folder) / "people.csv"
    if not path.exists():
        return {}
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(int(r["customer"]), []).append(
                (float(r["t"]), float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"])))
    return out


def load_meta(folder):
    path = Path(folder) / "meta.json"
    return json.loads(path.read_text()) if path.exists() else {}
