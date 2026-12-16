"""Train ST-GCN (and the comparison baselines) on keypoint windows.

    python -m edge.train                         # synthetic stand-in data (default, ~2-4 min on CPU)
    python -m edge.train --data data/processed/keypoints.npz   # your own clips (python -m edge.extract)

Writes
    models/stgcn_sim.pt (synthetic; models/stgcn.pt with --data), models/lstm.pt, models/rf.pkl, models/rules.json
    results/edge_compare/metrics.json and table.md: classical rules vs random forest
        (hand-crafted features) vs LSTM vs ST-GCN: accuracy, macro F1, false alarm
        rate, recall per class, CPU latency per window, parameters.

SYNTHETIC DATA = THE CODE WORKS, NOT THE METHOD. Say so in the report.
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .features import handcrafted, rule_scores
from .skeleton import CLASSES, normalize, to_model_input
from .stgcn import LSTMBaseline, STGCN, save
from .synth import dataset

ROOT = Path(__file__).resolve().parents[1]


def metrics(y, p):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
    cm = confusion_matrix(y, p, labels=range(len(CLASSES)))
    normal = y == 0
    return {"accuracy": round(float(accuracy_score(y, p)), 4),
            "macro_f1": round(float(f1_score(y, p, average="macro")), 4),
            "false_alarm_rate": round(float((p[normal] != 0).mean()), 4) if normal.any() else None,
            "recall": {c: round(float(r), 4) for c, r in zip(CLASSES, recall_score(y, p, labels=range(len(CLASSES)),
                                                                                   average=None, zero_division=0))},
            "confusion": cm.tolist()}


def augment(xb, rng):
    """Small rotation / scale / jitter on normalised windows (N, T, V, 3)."""
    xb = xb.copy()
    n = len(xb)
    ang = rng.uniform(-0.15, 0.15, n)
    sc = rng.uniform(0.9, 1.1, n)
    c, s = np.cos(ang) * sc, np.sin(ang) * sc
    x, y = xb[..., 0].copy(), xb[..., 1].copy()
    xb[..., 0] = c[:, None, None] * x - s[:, None, None] * y
    xb[..., 1] = s[:, None, None] * x + c[:, None, None] * y
    xb[..., :2] += rng.normal(0, 0.01, xb[..., :2].shape)
    xb[xb[..., 2] == 0] = 0
    return xb


def train_net(model, Xtr, ytr, Xva, yva, epochs, lr=2e-3, bs=64, seed=0, log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * int(np.ceil(len(Xtr) / bs)))
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    best, best_state = -1, None
    Xva_t = torch.tensor(to_model_input(Xva))
    for ep in range(epochs):
        model.train()
        idx = rng.permutation(len(Xtr))
        tot = 0
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            xb = torch.tensor(to_model_input(augment(Xtr[b], rng)))
            loss = lossf(model(xb), torch.tensor(ytr[b]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            acc = (model(Xva_t).argmax(1).numpy() == yva).mean()
        if acc >= best:
            best, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}
        log(f"  epoch {ep + 1:2d}/{epochs}  loss {tot / len(Xtr):.3f}  val acc {acc:.3f}")
    model.load_state_dict(best_state)
    model.eval()
    return model


def predict_net(model, X):
    with torch.no_grad():
        return torch.softmax(model(torch.tensor(to_model_input(X))), 1).numpy()


def latency(fn, x1, reps=200):
    for _ in range(10):
        fn(x1)
    t = time.perf_counter()
    for _ in range(reps):
        fn(x1)
    return (time.perf_counter() - t) / reps * 1000


def fit_rules(sc, y):
    best = (-1, 0, 0)
    for tc in np.quantile(sc[:, 0], np.linspace(0.3, 0.98, 35)):
        for td in np.quantile(sc[:, 1], np.linspace(0.3, 0.98, 35)):
            p = rules_predict(sc, tc, td)
            acc = (p == y).mean()
            if acc > best[0]:
                best = (acc, float(tc), float(td))
    return {"conceal_t": best[1], "damage_t": best[2]}


def rules_predict(sc, tc, td):
    p = np.zeros(len(sc), int)
    c, d = sc[:, 0] / max(tc, 1e-6), sc[:, 1] / max(td, 1e-6)
    p[(c > 1) & (c >= d)] = 1
    p[(d > 1) & (d > c)] = 2
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="npz with X (N,T,17,3 pixels), y, split (train/val/test); default synthetic")
    ap.add_argument("--n", type=int, default=1200, help="synthetic windows per class for training")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--out", default=str(ROOT / "results" / "edge_compare"))
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    out, mdir = Path(a.out), Path(a.models)
    out.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    if a.data:
        d = np.load(a.data, allow_pickle=True)
        sp = d["split"]
        raw = {k: (d["X"][sp == k], d["y"][sp == k]) for k in ("train", "val", "test")}
        source = f"own data: {a.data}"
        tests = {"test": raw["test"]}
    else:
        raw = {"train": dataset(a.n, seed=1)[:2], "val": dataset(max(100, a.n // 5), seed=2)[:2],
               "test": dataset(max(150, a.n // 4), seed=3)[:2]}
        source = "SYNTHETIC stick-figure keypoints (edge/synth.py), NOT real footage"
        # harder test: more noise, more missing joints (what a real pose model gives)
        from . import synth
        rng = np.random.default_rng(4)
        Xh, yh = [], []
        for c in range(len(CLASSES)):
            for _ in range(max(150, a.n // 4)):
                s, _ = synth.sample(c, rng, noise=0.02, drop=0.12)
                Xh.append(s); yh.append(c)
        tests = {"test": raw["test"], "test_noisy": (np.stack(Xh), np.array(yh))}
    norm = {k: (np.stack([normalize(s) for s in X]), y) for k, (X, y) in raw.items()}
    tests_n = {k: (np.stack([normalize(s) for s in X]), y) for k, (X, y) in tests.items()}
    print(f"data: {source}; train {len(norm['train'][1])}, val {len(norm['val'][1])}, "
          + ", ".join(f"{k} {len(v[1])}" for k, v in tests_n.items()) + f" ({time.time() - t0:.0f}s)")
    Xtr, ytr = norm["train"]
    Xva, yva = norm["val"]
    rows = {}

    # 1. classical rules (no learning; 2 thresholds fitted on val)
    sc = {k: np.array([rule_scores(s) for s in X]) for k, (X, _) in {**tests_n, "val": norm["val"]}.items()}
    rules = fit_rules(sc["val"], yva)
    (mdir / "rules.json").write_text(json.dumps(rules, indent=1))
    rows["Classical rules (hand-written, 2 thresholds)"] = {
        k: metrics(y, rules_predict(sc[k], rules["conceal_t"], rules["damage_t"])) for k, (_, y) in tests_n.items()}
    rows["Classical rules (hand-written, 2 thresholds)"]["latency_ms"] = latency(lambda s: rule_scores(s), Xva[0], 100)
    rows["Classical rules (hand-written, 2 thresholds)"]["params"] = 2

    # 2. random forest on hand-crafted features
    from sklearn.ensemble import RandomForestClassifier
    F = {k: np.stack([handcrafted(s) for s in X]) for k, (X, _) in {**tests_n, "train": norm["train"]}.items()}
    rf = RandomForestClassifier(300, min_samples_leaf=2, n_jobs=-1, random_state=0).fit(F["train"], ytr)
    pickle.dump(rf, open(mdir / "rf.pkl", "wb"))
    r = rows["Random forest (40 hand-crafted motion features)"] = {
        k: metrics(y, rf.predict(F[k])) for k, (_, y) in tests_n.items()}
    rf.n_jobs = 1
    r["latency_ms"] = latency(lambda s: rf.predict(handcrafted(s)[None]), Xva[0], 50)
    r["params"] = int(sum(e.tree_.node_count for e in rf.estimators_))

    # 3. LSTM, 4. ST-GCN
    for name, M, fname in (("LSTM (2x96, keypoints)", LSTMBaseline, "lstm.pt"),
                           ("ST-GCN (COCO-17 graph, 6 blocks)", STGCN, "stgcn.pt" if a.data else "stgcn_sim.pt")):
        print(f"training {name}")
        model = train_net(M(), Xtr, ytr, Xva, yva, a.epochs)
        save(model, mdir / fname, {"classes": CLASSES, "T": int(Xtr.shape[1]), "trained_on": source,
                                   "val_acc": float((predict_net(model, Xva).argmax(1) == yva).mean())})
        r = rows[name] = {k: metrics(y, predict_net(model, X).argmax(1)) for k, (X, y) in tests_n.items()}
        x1 = torch.tensor(to_model_input(Xva[:1]))
        with torch.no_grad():
            r["latency_ms"] = latency(lambda x: model(x), x1)
        r["params"] = int(sum(p.numel() for p in model.parameters()))

    # table
    tnames = list(tests_n)
    lines = [f"# Keypoint action recognition: classical vs deep\n",
             f"Data: **{source}**. {len(ytr)} training windows of 30 frames (2 s at 15 fps), classes "
             f"{', '.join(CLASSES)}. CPU: {torch.get_num_threads()} threads, batch 1.\n"]
    for k in tnames:
        lines += [f"\n## {k} ({len(tests_n[k][1])} windows)\n",
                  "| Method | Accuracy | Macro F1 | False alarm rate | Conceal recall | Damage recall | "
                  "Latency / window | Windows/s | Params |", "|---|---|---|---|---|---|---|---|---|"]
        for name, r in rows.items():
            m = r[k]
            lines.append(f"| {name} | {m['accuracy']:.1%} | {m['macro_f1']:.3f} | {m['false_alarm_rate']:.1%} | "
                         f"{m['recall']['CONCEALMENT']:.1%} | {m['recall']['DAMAGE']:.1%} | {r['latency_ms']:.2f} ms | "
                         f"{1000 / r['latency_ms']:.0f} | {r['params']:,} |")
    lines.append("\nFalse alarm rate = share of NORMAL windows called CONCEALMENT or DAMAGE (each one would put "
                 "a customer's checkout on hold until staff look). `test_noisy` adds 3x keypoint noise and 4x missing "
                 "joints, closer to what YOLOv8-pose gives on CCTV.")
    if not a.data:
        lines.append("\n**These numbers are on synthetic stick figures. They show the pipeline works; they say "
                     "nothing about real shoplifting footage.**")
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({"source": source, "rows": rows}, indent=1))
    print("\n".join(lines))
    print(f"\nmodels -> {mdir}, results -> {out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
