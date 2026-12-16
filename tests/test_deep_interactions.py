"""Checks the pick / conceal logic with hand-made tracks (no model, no video).

    python -m pytest tests/test_deep_interactions.py -q
    python tests/test_deep_interactions.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cv.deep.config import DeepConfig  # noqa: E402
from cv.deep.interactions import InteractionTracker  # noqa: E402
from cv.deep.rules import classify  # noqa: E402

FPS = 25


def run(frames):
    it = InteractionTracker(DeepConfig(), FPS)
    for tr in frames:
        it.update({k: np.array(tr.get(k, []), float).reshape(-1, 6) for k in ("person", "product", "bag")})
    feats, series = it.finish()
    return it, classify(feats, series, DeepConfig().rules)


PERSON = [200, 100, 300, 400]           # 100 x 300 px person standing at the shelf
SHELF_ITEM = [310, 150, 330, 180]       # product on the shelf at arm's reach


def person(box=PERSON, pid=1):
    return [*box, pid, 0.9]


def product(box, qid=7):
    return [*box, qid, 0.6]


def lerp(a, b, t):
    return [a[i] + (b[i] - a[i]) * t for i in range(4)]


WAIST = [240, 260, 260, 290]


def test_normal_browsing():
    # shelf product overlaps the person box but never moves -> not held
    _, label = run([{"person": [person()], "product": [product(SHELF_ITEM)]}] * 100)
    assert label == "normal"


def test_pick_kept_visible():
    frames = [{"person": [person()], "product": [product(SHELF_ITEM)]}] * 10
    frames += [{"person": [person()], "product": [product(lerp(SHELF_ITEM, WAIST, k / 20))]} for k in range(20)]
    frames += [{"person": [person()], "product": [product(WAIST)]}] * 40     # holds it in front, visible
    it, label = run(frames)
    assert label == "pick", label
    assert it.cart[1] == [7]


def test_conceal_vanishes_on_body():
    frames = [{"person": [person()], "product": [product(SHELF_ITEM)]}] * 10
    frames += [{"person": [person()], "product": [product(lerp(SHELF_ITEM, WAIST, k / 20))]} for k in range(20)]
    frames += [{"person": [person()], "product": [product(WAIST)]}] * 10
    frames += [{"person": [person()]}] * 50                                  # gone, person still there
    it, label = run(frames)
    assert label == "conceal", label
    assert [e["type"] for e in it.events] == ["pick", "conceal"]


def test_walks_out_with_item_is_not_conceal():
    frames = [{"person": [person()], "product": [product(SHELF_ITEM)]}] * 10
    frames += [{"person": [person()], "product": [product(lerp(SHELF_ITEM, WAIST, k / 20))]} for k in range(20)]
    frames += [{"person": [person()], "product": [product(WAIST)]}] * 10
    frames += [{}] * 50                                                      # both leave the frame together
    _, label = run(frames)
    assert label == "pick", label


def test_put_back_on_shelf_is_pick():
    up = [{"person": [person()], "product": [product(lerp(SHELF_ITEM, WAIST, k / 20))]} for k in range(20)]
    frames = [{"person": [person()], "product": [product(SHELF_ITEM)]}] * 10 + up
    frames += [{"person": [person()], "product": [product(WAIST)]}] * 15
    frames += up[::-1] + [{"person": [person()], "product": [product(SHELF_ITEM)]}] * 30
    it, label = run(frames)
    assert label == "pick", label
    assert [e["type"] for e in it.events] == ["pick", "putback"]
    assert it.cart[1] == []                  # Step 6: put back = out of the virtual cart


def test_track_id_switch_cancels_conceal():
    # product disappears for a moment and comes back under a new track id nearby
    frames = [{"person": [person()], "product": [product(SHELF_ITEM)]}] * 10
    frames += [{"person": [person()], "product": [product(lerp(SHELF_ITEM, WAIST, k / 20))]} for k in range(20)]
    frames += [{"person": [person()]}] * 5
    frames += [{"person": [person()], "product": [product(WAIST, qid=9)]}] * 40
    _, label = run(frames)
    assert label != "conceal", label


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
