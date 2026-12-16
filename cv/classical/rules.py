"""Hand-written decision rules on top of the classical features, plus a small
grid search that tunes their thresholds on the training split."""
import itertools

import numpy as np

from .features import pocket_after_reach

LABELS = ["normal", "pick", "conceal"]


def classify(feats, series, rules, window_s):
    if feats["person_frac"] < rules["min_person_frac"]:
        return "normal"
    pocket_after = pocket_after_reach(series["reach"], series["pocket"], series["fps"],
                                      rules["reach_thresh"], window_s)
    if pocket_after > rules["conceal_thresh"]:
        return "conceal"   # reach out, then hand at pocket/bag soon after
    if feats["reach_p95"] > rules["reach_thresh"]:
        return "pick"      # reached out but no pocket motion
    return "normal"


def metrics(y_true, y_pred):
    y_true, y_pred = list(y_true), list(y_pred)
    n = len(y_true)
    cm = {t: {p: 0 for p in LABELS} for t in LABELS}
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    per = {}
    for c in LABELS:
        tp = cm[c][c]
        fp = sum(cm[t][c] for t in LABELS if t != c)
        fn = sum(cm[c][p] for p in LABELS if p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[c] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}
    normals = [p for t, p in zip(y_true, y_pred) if t == "normal"]
    non_conceal = [p for t, p in zip(y_true, y_pred) if t != "conceal"]
    present = [c for c in LABELS if per[c]["support"]]
    return {
        "n_clips": n,
        "accuracy": sum(t == p for t, p in zip(y_true, y_pred)) / n if n else 0.0,
        "macro_f1": float(np.mean([per[c]["f1"] for c in present])) if present else 0.0,
        # normal clip flagged as pick or conceal
        "false_alarm_rate": (sum(p != "normal" for p in normals) / len(normals)) if normals else None,
        # clip that is not a theft but would send a staff alert
        "false_alert_rate_conceal": (sum(p == "conceal" for p in non_conceal) / len(non_conceal))
        if non_conceal else None,
        "per_class": per,
        "confusion": cm,
    }


def fit(items, base_rules, window_s):
    """items: list of (feats, series, label). Grid-search thresholds for best
    macro-F1 on these items, breaking ties by lower false alarm rate."""
    reach_vals = np.array([f["reach_p95"] for f, _, _ in items])
    reach_grid = sorted(set(np.round(np.quantile(reach_vals, np.linspace(0.05, 0.95, 19)), 4)))
    conceal_grid = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.15, 0.20]
    person_grid = [0.05, 0.10, 0.20, 0.30]
    best, best_key = dict(base_rules), None
    for r, c, p in itertools.product(reach_grid, conceal_grid, person_grid):
        rules = {"reach_thresh": float(r), "conceal_thresh": c, "min_person_frac": p}
        pred = [classify(f, s, rules, window_s) for f, s, _ in items]
        m = metrics([y for _, _, y in items], pred)
        key = (m["macro_f1"], -(m["false_alarm_rate"] or 0.0))
        if best_key is None or key > best_key:
            best, best_key = rules, key
    return best
