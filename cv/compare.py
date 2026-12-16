"""Step 9 helper: put several metrics.json files side by side.

    python -m cv.compare results/classical results/deep_coco results/deep
writes results/comparison.md (test split if present, else all clips).
"""
import json
import sys
from pathlib import Path


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def fps(r):
    # keypoint-only runs (e.g. synthetic stick figures) skip decode, detect and pose,
    # so their FPS is not a real end-to-end speed
    if r.get("machine") == "synthetic data":
        return "n/a (no video)"
    return f"{r['speed']['fps_mean']:.1f}"


def main():
    dirs = [Path(d) for d in sys.argv[1:]] or [Path("results/classical"), Path("results/deep")]
    rows = ["| Method | Clips | Accuracy | Macro F1 | False alarm rate | False staff alerts | Conceal recall | FPS | Hardware |",
            "|---|---|---|---|---|---|---|---|---|"]
    for d in dirs:
        f = d / "metrics.json"
        if not f.exists():
            print("skip, no", f)
            continue
        r = json.loads(f.read_text())
        m = r.get("test") or r["all"]
        name = r.get("pipeline", "Classical (MOG2 + Canny + HOG + rules)")
        if "weights" in r:
            name += f" [{Path(r['weights']).name}]"
        rows.append(f"| {name} | {m['n_clips']} | {pct(m['accuracy'])} | {m['macro_f1']:.3f} | "
                    f"{pct(m['false_alarm_rate'])} | {pct(m['false_alert_rate_conceal'])} | "
                    f"{pct(m['per_class']['conceal']['recall'])} | {fps(r)} | {r['machine']} |")
    out = Path("results/comparison.md")
    out.parent.mkdir(exist_ok=True)
    out.write_text("# Classical vs deep learning\n\n" + "\n".join(rows) + "\n\n"
                   "Run every method on the same clips and splits. FPS depends on the machine: "
                   "compare methods on the same hardware, or report both.\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
