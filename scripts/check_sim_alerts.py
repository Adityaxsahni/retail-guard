"""Does a model still behave in the simulated store (the hosted demo)?

    python scripts/check_sim_alerts.py models/stgcn.npz [more models...] [--minutes 6] [--thresholds 0.7,0.85,0.93]

Plays scripted customers (conceal, damage, normal basket, phone-to-own-pocket)
on the simulated cameras with ambient shoppers walking around, runs the live
detector (2 of 3 windows over the threshold, 30 s cooldown) and prints, per
threshold, which scripted acts alerted and how many alerts the ordinary
shoppers raised. Used to pick the hosted store's thresholds in server/live.py.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from edge.detector import BehaviorDetector  # noqa: E402
from edge.sim import SimCamera, SimDirector  # noqa: E402

KINDS = ["conceal", "damage", "normal", "hard_negative"]


def run(model, th, minutes, seed):
    cams = [SimCamera(f"CAM-{k[:3].upper()}", k, seed=i + seed) for i, k in
            enumerate(["electronics", "apparel", "grocery"])]
    d = SimDirector(cams, seed=seed, ambient=True)
    dets = {c.code: BehaviorDetector(model, cooldown_s=30, thresholds={"CONCEALMENT": th, "DAMAGE": th}) for c in cams}
    t0 = 10_000.0
    scripted = {}
    t = t0 + 5
    while t < t0 + minutes * 60 - 40:
        for k in KINDS:
            s = d.scenario(k, start=t)
            scripted[s["track_id"]] = k
            t += 22
    got = Counter()
    ambient = Counter()
    for i in range(int(minutes * 60 * 15)):
        now = t0 + i / 15
        d.tick(now)
        for c in cams:
            _, people = c.frame(now)
            for e in dets[c.code].update(now, people):
                k = scripted.get(e["track_id"])
                if k:
                    got[(k, e["behavior_type"])] += 1
                else:
                    ambient[e["behavior_type"]] += 1
    n = Counter(scripted.values())
    return n, got, ambient


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--minutes", type=float, default=6)
    ap.add_argument("--thresholds", default="0.7,0.85,0.93")
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()
    for m in a.models:
        for th in map(float, a.thresholds.split(",")):
            n, got, amb = run(m, th, a.minutes, a.seed)
            print(f"{m} @ {th}: conceal {got[('conceal', 'CONCEALMENT')]}/{n['conceal']}, "
                  f"damage {got[('damage', 'DAMAGE')]}/{n['damage']}, "
                  f"normal falsely alerted {sum(v for (k, _), v in got.items() if k == 'normal')}/{n['normal']}, "
                  f"phone-pocket falsely alerted {sum(v for (k, _), v in got.items() if k == 'hard_negative')}"
                  f"/{n['hard_negative']}, ambient shopper alerts {sum(amb.values())} ({dict(amb)}) "
                  f"in {a.minutes:g} min x 3 cameras", flush=True)


if __name__ == "__main__":
    main()
