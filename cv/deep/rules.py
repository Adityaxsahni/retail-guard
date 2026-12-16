"""Clip-level rules on top of the track features, plus a grid search that
tunes their thresholds on the training split (same idea as cv/classical)."""
import itertools

import numpy as np

from cv.classical.rules import LABELS, metrics  # same labels and metric definitions as the baseline

__all__ = ["LABELS", "metrics", "classify", "fit"]


def classify(feats, series, rules):
    if feats["person_frac"] < rules["min_person_frac"]:
        return "normal"
    if any(h >= rules["conceal_held_s"] for h in series["vanish_held"]):
        return "conceal"   # held a product, then it vanished on the body with the person still in view
    if feats["max_held_s"] >= rules["pick_held_s"]:
        return "pick"      # held a product long enough, it stayed visible
    return "normal"


def fit(items, base_rules):
    """items: list of (feats, series, label). Best macro F1, ties -> lower false alarm rate."""
    pick_grid = [0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    conceal_grid = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 99.0]   # 99 = never call conceal
    person_grid = [0.05, 0.10, 0.20, 0.30]
    def score(rules):
        pred = [classify(f, s, rules) for f, s, _ in items]
        m = metrics([y for _, _, y in items], pred)
        return (m["macro_f1"], -(m["false_alarm_rate"] or 0.0), -(m["false_alert_rate_conceal"] or 0.0))

    best = dict(base_rules)
    best_key = score(best)          # the hand-set rules win ties, so --fit only moves for a real gain
    for pk, cc, pp in itertools.product(pick_grid, conceal_grid, person_grid):
        rules = {"pick_held_s": pk, "conceal_held_s": cc, "min_person_frac": pp}
        key = score(rules)
        if key > best_key:
            best, best_key = rules, key
    return best
