"""Add STG-NF (pretrained, ICCV 2023) to the real-footage comparison and combine it with ST-GCN.

    python -m edge.train_real          # first: ST-GCN etc., writes results/real_poselift/oof_predictions.npz
    bash scripts/get_stgnf.sh          # STG-NF code + pretrained checkpoints (third_party/, not committed)
    python -m edge.compare_real        # -> results/real_poselift/table.md, metrics_all.json

Uses exactly the same videos, folds and test windows as edge.train_real. STG-NF variants:
  * pretrained on ShanghaiTech (the authors' checkpoint), no PoseLift data at all;
  * fine-tuned per fold on the fold's NORMAL training windows (unsupervised, the PoseLift paper's protocol);
  * fine-tuned per fold with the fold's labels (supervised mode: shoplifting windows pushed to the -R prior).
Ensemble = mean of the two models' rank-normalised scores (rank over all test windows, no labels used).

Different methods output different kinds of score (class probability, negative log-likelihood), so
"what staff would see" is compared at the same alert budget: for each method, the threshold that gives at
most 2 (or 5) false alerts per hour of normal footage, and how many shoplifting videos it then catches.
That picks one threshold per method on the test predictions, like reading a point off a ROC curve:
it is a comparison of methods, not a tuned deployment setting.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import poselift, stgnf
from .train_real import (METHODS, T, build, folds_by_video, frame_auc, replay_detector, split_val, window_metrics)

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (2.0, 5.0, 10.0, 20.0, 50.0)


def ranks(s):
    r = np.empty(len(s), np.float64)
    r[np.argsort(s, kind="stable")] = np.arange(len(s))
    return (r / max(len(s) - 1, 1)).astype(np.float32)


def as_probs(score):
    """1-D anomaly score in [0, 1] -> (N, 3) pseudo-probabilities (NORMAL, CONCEALMENT, DAMAGE) for the shared metrics."""
    p = np.zeros((len(score), 3), np.float32)
    p[:, 1] = score
    p[:, 0] = 1 - score
    return p


def at_budget(vids, te, prob, budget):
    """Lowest threshold whose replayed false alerts/hour <= budget."""
    best = None
    for thr in np.unique(np.quantile(1 - prob[:, 0], np.linspace(0.5, 0.9999, 100))):
        r = replay_detector(vids, te, prob, float(thr))
        if r["false_alerts_per_hour"] <= budget:
            if best is None or r["catch_rate"] > best["catch_rate"]:
                best = r
            break       # thresholds ascending: the first that fits the budget catches the most
    return best or replay_detector(vids, te, prob, 1.01)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(poselift.DEFAULT_DIR))
    ap.add_argument("--out", default=str(ROOT / "results" / "real_poselift"))
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--hop-neg", type=int, default=6)
    ap.add_argument("--hop-pos", type=int, default=1)
    ap.add_argument("--hop-test", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--reuse", action="store_true", help="reuse oof_stgnf.npz from an earlier run (only re-score)")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    out = Path(a.out)
    oof = np.load(out / "oof_predictions.npz")
    vids = poselift.load_all(a.data)
    fold = folds_by_video(vids, a.folds, a.seed)

    raw_all, te_parts, vids_all, extra = [], [], [], {"zero": [], "unsup": [], "sup": []}
    for f in range(a.folds):
        tr_idx = [i for i in range(len(vids)) if fold[i] != f]
        te_idx = [i for i in range(len(vids)) if fold[i] == f]
        tr_idx, _ = split_val(tr_idx, vids, seed=a.seed)
        te_vids = [vids[i] for i in te_idx]
        te = build(te_vids, a.hop_test, a.hop_test, train=False)
        # STG-NF needs raw pixel windows (its own normalisation), so rebuild them alongside
        raw = [w[0] for v in te_vids for t in v.tracks for w in poselift.windows(t, T, a.hop_test)]
        Xte = None if a.reuse else stgnf.to_input(raw)
        print(f"fold {f + 1}: {len(raw)} test windows", flush=True)
        te = dict(te); te["vid"] = te["vid"] + len(vids_all)
        vids_all += te_vids
        te_parts.append(te)
        if a.reuse:
            continue
        extra["zero"].append(stgnf.nll(stgnf.build(), Xte))
        trw = [w for i in tr_idx for t in vids[i].tracks for w in poselift.windows(t, T, a.hop_neg)]
        Xn = stgnf.to_input([w[0] for w in trw if w[2] == 0])
        extra["unsup"].append(stgnf.nll(stgnf.fit(stgnf.build(), Xn, epochs=a.epochs, seed=a.seed,
                                                  log=lambda *_: None), Xte))
        tb = [w for i in tr_idx if vids[i].shoplifting for t in vids[i].tracks for w in poselift.windows(t, T, a.hop_pos)
              if w[1] == 1 and w[4]]
        Xs = np.concatenate([Xn, stgnf.to_input([w[0] for w in tb])])
        ys = np.concatenate([np.zeros(len(Xn), int), np.ones(len(tb), int)])
        extra["sup"].append(stgnf.nll(stgnf.fit(stgnf.build(R=10.0), Xs, ys, epochs=a.epochs, seed=a.seed,
                                                log=lambda *_: None), Xte))
    te = {k: np.concatenate([p[k] for p in te_parts]) for k in te_parts[0]}
    assert len(te["y"]) == len(oof["y"]) and (te["end"] == oof["end"]).all(), "folds differ from train_real's run"

    probs = {m: oof[f"p{i}"] for i, m in enumerate(METHODS)}
    if a.reuse:
        z = np.load(out / "oof_stgnf.npz")
        zero, unsup, sup = z["zero"], z["unsup"], z["sup"]
    else:
        zero, unsup, sup = (np.concatenate(extra[k]) for k in ("zero", "unsup", "sup"))
    probs["STG-NF pretrained (ShanghaiTech), no PoseLift training"] = as_probs(ranks(zero))
    probs["STG-NF fine-tuned, normal only (paper protocol)"] = as_probs(ranks(unsup))
    probs["STG-NF fine-tuned, supervised"] = as_probs(ranks(sup))
    stg = 1 - probs[METHODS[4]][:, 0]
    probs["Ensemble: ST-GCN fine-tuned + STG-NF pretrained"] = as_probs((ranks(stg) + ranks(zero)) / 2)
    np.savez_compressed(out / "oof_stgnf.npz", zero=zero, unsup=unsup, sup=sup)

    keep = (te["frac"] == 0) | ((te["frac"] >= 0.5) & te["alone"])
    rows = {}
    for m, p in probs.items():
        s = 1 - p[:, 0]
        r = rows[m] = window_metrics(te["y"], p, keep) if m in METHODS else {}
        from sklearn.metrics import roc_auc_score
        r["window_auc"] = round(float(roc_auc_score(te["y"][keep], s[keep])), 4)
        r["frame_auc"] = frame_auc(vids_all, te, p)
        r["budget"] = {str(b): at_budget(vids_all, te, p, b) for b in BUDGETS}
        if m in METHODS:
            r["detector_at_0.7"] = replay_detector(vids_all, te, p, 0.7)
        print(m, json.dumps({k: v for k, v in r.items() if k != "budget"}), flush=True)
        print("   ", {b: (x["caught"], x["false_alerts_per_hour"]) for b, x in r["budget"].items()}, flush=True)
    rep = json.loads((out / "metrics.json").read_text()) if (out / "metrics.json").is_file() else {}
    rep["all"] = rows
    (out / "metrics_all.json").write_text(json.dumps(rep, indent=1, default=str))
    (out / "table.md").write_text(table(rep, rows), encoding="utf-8")
    print(table(rep, rows))


def table(rep, rows):
    d = rep.get("data", {})
    L = ["# Real shoplifting footage (PoseLift): classical vs deep vs pretrained STG-NF\n",
         f"Data: **PoseLift** (WACV 2025): real ceiling CCTV of a US store, released as pose only (no video, no faces). "
         f"{d.get('videos', 151)} videos ({d.get('shoplifting_videos', 41)} with shoplifting), {d.get('minutes', 107.2)} min "
         f"at 15 fps. 5-fold cross-validation by video: every number is on videos the model did not train on.\n",
         "## Window level (2 s windows, one person each)\n",
         "Accuracy, recall and false alarm rate use each classifier's own decision (argmax). STG-NF only gives an "
         "anomaly score, so it has AUC only.\n",
         "| Method | Accuracy | Balanced acc. | Conceal recall | False alarm rate | Window AUC | Frame AUC |",
         "|---|---|---|---|---|---|---|"]
    for m, x in rows.items():
        if "accuracy" in x:
            L.append(f"| {m} | {x['accuracy']:.1%} | {x['balanced_accuracy']:.1%} | {x['conceal_recall']:.1%} | "
                     f"{x['false_alarm_rate']:.1%} | {x['window_auc']:.3f} | {x['frame_auc']:.3f} |")
        else:
            L.append(f"| {m} | - | - | - | - | {x['window_auc']:.3f} | {x['frame_auc']:.3f} |")
    L += ["\nPublished on PoseLift (unsupervised, frame AUC on the Test split): STG-NF 0.675, TSGAD 0.634, "
          "GEPC 0.606. Our frame AUC is also on the 47 Test videos.\n",
          "## What staff would see, at the same alert budget\n",
          "Live rule replayed per person: a window every 0.4 s, alert when 2 of the last 3 are over the threshold, "
          "30 s cooldown. For each method, the threshold is the lowest that keeps false alerts at or under the budget "
          "over all normal footage (1.76 h); then: how many of the 41 shoplifting videos raised an alert during the act.\n",
          "| Method | " + " | ".join(f"<= {b:g} false alerts/h" for b in BUDGETS) + " |",
          "|---|" + "---|" * len(BUDGETS)]
    for m, x in rows.items():
        L.append(f"| {m} | " + " | ".join(f"{x['budget'][str(b)]['caught']}/{x['budget'][str(b)]['shoplifting_videos']}"
                                         for b in BUDGETS) + " |")
    if "latency_ms_numpy" in rep:
        L.append(f"\nDeployed ST-GCN: {rep['params']:,} parameters, {rep['latency_ms_numpy']} ms per window in NumPy "
                 f"(1 core), {rep['latency_ms_torch']} ms in PyTorch.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
