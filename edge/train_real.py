"""Train and test the keypoint models on REAL shoplifting footage (PoseLift).

    python -m edge.train_real                       # 5-fold cross-validation + final model (~40-70 min, 4 CPU cores)
    python -m edge.train_real --folds 0             # final model only
    python -m edge.train_real --data <dir>          # Pickle_files folder (default data/raw/poselift/Pickle_files)

What it does
  1. Loads PoseLift (edge/poselift.py): 151 real videos from a store's ceiling
     cameras, 41 with shoplifting, as COCO-17 pose tracks.
  2. 5-fold cross-validation BY VIDEO (a video's windows never sit in both
     train and test), stratified so every fold has shoplifting videos. Every
     video is tested exactly once, by a model that never saw it.
     Methods, same windows and folds:
       - hand-written rules (2 thresholds fitted on validation)
       - random forest on 40 hand-crafted features
       - LSTM, trained from scratch
       - ST-GCN, trained from scratch
       - ST-GCN, fine-tuned from our existing model (models/stgcn_sim.pt, trained
         on synthetic stick figures) = the "pretrained" start
       - the existing synthetic ST-GCN as it is (zero-shot), for reference
  3. Reports, on real footage only:
       - window level: accuracy, conceal recall, false alarm rate (2 s windows)
       - frame level AUC-ROC on the 47 PoseLift test videos (comparable in
         spirit, not protocol, to the paper's 67.5 for STG-NF: they train
         unsupervised on normal videos only, we train supervised)
       - what staff would see: the live detector rule (2 of 3 windows over the
         threshold, 30 s cooldown per person) replayed per person, giving
         shoplifting videos caught and false alerts per hour of normal footage
  4. Trains the final ST-GCN (fine-tuned, all videos, 15% held out for early
     stopping) -> models/stgcn.pt + models/stgcn.npz (NumPy): the model for REAL cameras.
     Simulated cameras keep models/stgcn_sim.* (python -m edge.train): the real-data model raised false
     alerts on the simulator's cartoon shoppers (scripts/check_sim_alerts.py).

Training mix: real NORMAL and CONCEALMENT windows, plus a small replay of
synthetic windows (all three classes) so the model keeps a DAMAGE class
(PoseLift has no damage) and does not forget the simulated store's actions.
Real windows whose shoplifting label cannot be pinned on one person (several
people in a labelled frame) are left out of training; they are still scored.
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import poselift
from .features import handcrafted, rule_scores
from .skeleton import CLASSES, normalize, to_model_input
from .stgcn import LSTMBaseline, STGCN, load as load_torch, save
from .synth import dataset as synth_dataset
from .train import augment, latency

ROOT = Path(__file__).resolve().parents[1]
T = 30
COOLDOWN_F = 30 * poselift.FPS          # detector cooldown_s=30
STRIDE_F = 6                            # detector stride_s=0.4 at 15 fps
MARGIN_F = 2 * poselift.FPS             # an alert up to 2 s after a labelled act still counts as a catch


# ---------------------------------------------------------------- data
def build(vids, hop_neg, hop_pos, train=True):
    """-> dict X (N,T,17,3) normalised, y, frac, vid, pid, end, alone."""
    X, y, frac, vid, pid, end, alone = [], [], [], [], [], [], []
    for vi, v in enumerate(vids):
        for tr in v.tracks:
            for hop in ((hop_neg, hop_pos) if (train and v.shoplifting) else (hop_neg,)):
                for k, lab, fr, e, al in poselift.windows(tr, T, hop):
                    if train:
                        if hop == hop_neg and fr > 0:
                            continue             # positive-ish windows come from the dense pass
                        if hop == hop_pos and (fr < 0.5 or not al):
                            continue             # unclear / not pinned on one person: not used for training
                    X.append(normalize(k)); y.append(lab); frac.append(fr); vid.append(vi); pid.append(tr.pid)
                    end.append(e); alone.append(al)
    if not X:
        return None
    return {"X": np.stack(X).astype(np.float32), "y": np.array(y), "frac": np.array(frac), "vid": np.array(vid),
            "pid": np.array(pid), "end": np.array(end), "alone": np.array(alone)}


def folds_by_video(vids, k, seed=0):
    rng = np.random.default_rng(seed)
    f = np.zeros(len(vids), int)
    for flag in (True, False):
        idx = np.array([i for i, v in enumerate(vids) if v.shoplifting == flag])
        rng.shuffle(idx)
        f[idx] = np.arange(len(idx)) % k
    return f


def split_val(idx, vids, frac=0.15, seed=0):
    rng = np.random.default_rng(seed)
    va = []
    for flag in (True, False):
        g = [i for i in idx if vids[i].shoplifting == flag]
        rng.shuffle(g)
        va += g[:max(1, int(round(len(g) * frac)))]
    return [i for i in idx if i not in set(va)], va


def synth_replay(n, seed):
    X, y, _ = synth_dataset(n, seed=seed)
    return np.stack([normalize(s) for s in X]).astype(np.float32), np.asarray(y)


# ---------------------------------------------------------------- training
def train_net(model, Xtr, ytr, Xva, yva, epochs, lr, bs=64, seed=0, log=print, keep_last=False):
    """Class-weighted cross-entropy; keeps the epoch with the best validation balanced accuracy
    (or the last epoch with keep_last, for the final model trained on every video)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    counts = np.bincount(ytr, minlength=len(CLASSES)).astype(float)
    w = torch.tensor(np.where(counts > 0, counts.sum() / (len(CLASSES) * np.maximum(counts, 1)), 0), dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(len(Xtr) / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        idx = rng.permutation(len(Xtr))
        tot = 0.0
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            xb = torch.tensor(to_model_input(augment(Xtr[b], rng)))
            loss = lossf(model(xb), torch.tensor(ytr[b]))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        p = predict(model, Xva).argmax(1)
        bal = np.mean([(p[yva == c] == c).mean() for c in np.unique(yva)])
        if bal >= best or keep_last:
            best, best_state = bal, {k: v.clone() for k, v in model.state_dict().items()}
        log(f"    epoch {ep + 1:2d}/{epochs}  loss {tot / len(Xtr):.3f}  val balanced acc {bal:.3f}")
    model.load_state_dict(best_state)
    model.eval()
    return model


def predict(model, X, bs=512):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(torch.softmax(model(torch.tensor(to_model_input(X[i:i + bs]))), 1).numpy())
    return np.concatenate(out) if out else np.zeros((0, len(CLASSES)), np.float32)


def fit_conceal_rule(sc, y):
    best = (-1, 1.0)
    for t in np.quantile(sc, np.linspace(0.2, 0.995, 80)):
        p = sc > t
        bal = np.mean([(p[y == 1]).mean(), (~p[y == 0]).mean()])
        if bal > best[0]:
            best = (bal, float(t))
    return best[1]


# ---------------------------------------------------------------- evaluation
def window_metrics(y, prob, keep):
    """Unambiguous real windows only: normal = no labelled frame, positive = >=50% labelled and one person."""
    y, prob = y[keep], prob[keep]
    pred = prob.argmax(1)
    normal = y == 0
    return {"windows": int(len(y)), "positive_windows": int((y == 1).sum()),
            "accuracy": round(float(((pred != 0) == (y == 1)).mean()), 4),
            "balanced_accuracy": round(float(np.mean([(pred[y == 1] != 0).mean(), (pred[normal] == 0).mean()])), 4),
            "conceal_recall": round(float((pred[y == 1] == 1).mean()), 4),
            "false_alarm_rate": round(float((pred[normal] != 0).mean()), 4)}


def auc(scores, labels):
    from sklearn.metrics import roc_auc_score
    return round(float(roc_auc_score(labels, scores)), 4) if 0 < labels.sum() < len(labels) else None


def frame_auc(vids, test, prob):
    """Frame score = max over people and windows covering the frame of P(not normal). Test-split videos only."""
    S, L = [], []
    for vi, v in enumerate(vids):
        if v.split != "Test":
            continue
        s = np.zeros(v.n_frames, np.float32)
        m = test["vid"] == vi
        for e, p in zip(test["end"][m], 1 - prob[m, 0]):
            a = max(0, e - T + 1)
            s[a:e + 1] = np.maximum(s[a:e + 1], p)
        S.append(s); L.append(v.labels)
    return auc(np.concatenate(S), np.concatenate(L))


def replay_detector(vids, test, prob, thr, k=2, n=3):
    """Live rule per person: windows every 0.4 s, alert when >= k of the last n are >= thr, 30 s cooldown.
    A person is a track inside one video; an alert counts as a catch when it falls in a labelled shoplifting
    stretch (or up to 2 s after it), otherwise it is a false alert."""
    caught, n_shop, false_alerts, true_alerts = 0, 0, 0, 0
    normal_frames = 0
    pconc = 1 - prob[:, 0]
    for vi, v in enumerate(vids):
        m = np.where(test["vid"] == vi)[0]
        alerts = []
        for pid in np.unique(test["pid"][m]):
            mm = m[test["pid"][m] == pid]
            mm = mm[np.argsort(test["end"][mm])]
            ends = test["end"][mm]
            sel, last = [], -10 ** 9
            for j, e in enumerate(ends):            # thin to one window per 0.4 s, as the detector runs
                if e - last >= STRIDE_F or j == 0:
                    sel.append(mm[j]); last = e
            hist, last_alert = [], -10 ** 9
            # PoseLift clips are cut tight around the act (many are 1-2 s), so a person may only ever get one
            # window; then one window over the threshold is enough (k of n is for continuous video)
            need = min(k, n) if len(sel) >= n else 1
            for j in sel:
                hist = (hist + [pconc[j] >= thr])[-n:]
                e = test["end"][j]
                if sum(hist) >= need and e - last_alert >= COOLDOWN_F:
                    last_alert = e
                    alerts.append(e)
        lab = v.labels
        near = np.zeros(v.n_frames + MARGIN_F + 1, bool)
        for f in np.where(lab)[0]:
            near[f:f + MARGIN_F + 1] = True
        hit = [a for a in alerts if near[min(a, len(near) - 1)]]
        false_alerts += len(alerts) - len(hit)
        true_alerts += len(hit)
        normal_frames += int((lab == 0).sum())
        if v.shoplifting:
            n_shop += 1
            caught += bool(hit)
    hours = normal_frames / poselift.FPS / 3600
    return {"threshold": thr, "shoplifting_videos": n_shop, "caught": caught,
            "catch_rate": round(caught / max(n_shop, 1), 4), "false_alerts": false_alerts,
            "normal_hours": round(hours, 3), "false_alerts_per_hour": round(false_alerts / max(hours, 1e-9), 2)}


# ---------------------------------------------------------------- main
METHODS = ["Classical rules (hand-written)", "Random forest (40 hand-crafted features)", "LSTM (from scratch)",
           "ST-GCN (from scratch)", "ST-GCN (fine-tuned from our synthetic model)",
           "ST-GCN synthetic only (current model, no real data)"]


def run_fold(vids, tr_idx, te_idx, a, log):
    tr_idx, va_idx = split_val(tr_idx, vids, seed=a.seed)
    tr = build([vids[i] for i in tr_idx], a.hop_neg, a.hop_pos)
    va = build([vids[i] for i in va_idx], a.hop_neg, a.hop_pos)
    sx, sy = synth_replay(a.synth, seed=11)
    Xtr = np.concatenate([tr["X"], sx]); ytr = np.concatenate([tr["y"], sy])
    log(f"  train windows: real {len(tr['y'])} ({int(tr['y'].sum())} conceal) + synthetic {len(sy)}; "
        f"val {len(va['y'])} ({int(va['y'].sum())} conceal)")
    probs = {}
    te_vids = [vids[i] for i in te_idx]
    te = build(te_vids, a.hop_test, a.hop_test, train=False)

    # rules
    t = fit_conceal_rule(np.array([rule_scores(s)[0] for s in va["X"]]), va["y"])
    sc = np.array([rule_scores(s)[0] for s in te["X"]])
    p = np.zeros((len(sc), 3), np.float32); p[:, 0] = (sc <= t); p[:, 1] = (sc > t)
    probs[METHODS[0]] = p
    # random forest
    from sklearn.ensemble import RandomForestClassifier
    F = np.stack([handcrafted(s) for s in Xtr])
    rf = RandomForestClassifier(300, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=0).fit(F, ytr)
    pr = rf.predict_proba(np.stack([handcrafted(s) for s in te["X"]]))
    p = np.zeros((len(pr), 3), np.float32); p[:, rf.classes_] = pr
    probs[METHODS[1]] = p
    # nets
    for name, make, lr, ep in ((METHODS[2], lambda: LSTMBaseline(), 2e-3, a.epochs),
                               (METHODS[3], lambda: STGCN(), 2e-3, a.epochs),
                               (METHODS[4], lambda: load_torch(a.pretrained)[0], 5e-4, a.epochs)):
        log(f"  {name}")
        m = train_net(make(), Xtr, ytr, va["X"], va["y"], ep, lr, seed=a.seed, log=log if a.verbose else (lambda *_: None))
        probs[name] = predict(m, te["X"])
    probs[METHODS[5]] = predict(load_torch(a.pretrained)[0], te["X"])
    return te_vids, te, probs


def merge(parts):
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(poselift.DEFAULT_DIR))
    ap.add_argument("--folds", type=int, default=5, help="0 = skip cross-validation, only train the final model")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--hop-neg", type=int, default=6, help="frames between normal training windows")
    ap.add_argument("--hop-pos", type=int, default=1, help="frames between shoplifting training windows")
    ap.add_argument("--hop-test", type=int, default=3)
    ap.add_argument("--synth", type=int, default=300, help="synthetic replay windows per class")
    ap.add_argument("--pretrained", default=str(ROOT / "models" / "stgcn_sim.pt"), help="synthetic ST-GCN to start from")
    ap.add_argument("--out", default=str(ROOT / "results" / "real_poselift"))
    ap.add_argument("--models", default=str(ROOT / "models"))
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)
    if a.threads:
        torch.set_num_threads(a.threads)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *s: print(f"[{time.time() - t0:6.0f}s]", *s, flush=True)   # noqa: E731
    pretrained = Path(a.pretrained)
    a.pretrained = str(out / "_pretrained_synthetic.pt")
    if not Path(a.pretrained).is_file():          # keep the synthetic start even after the final model overwrites models/
        Path(a.pretrained).write_bytes(pretrained.read_bytes())

    vids = poselift.load_all(a.data)
    info = poselift.summary(vids)
    log("PoseLift:", info)
    report = {"data": info, "protocol": vars(a)}
    if not a.folds and (out / "metrics.json").is_file():      # keep the cross-validation results of an earlier run
        report = {**json.loads((out / "metrics.json").read_text()), **report}

    if a.folds:
        fold = folds_by_video(vids, a.folds, a.seed)
        parts, te_all, probs_all, vids_all = [], [], {m: [] for m in METHODS}, []
        for f in range(a.folds):
            log(f"fold {f + 1}/{a.folds}")
            te_vids, te, probs = run_fold(vids, [i for i in range(len(vids)) if fold[i] != f],
                                          [i for i in range(len(vids)) if fold[i] == f], a, log)
            te = dict(te); te["vid"] = te["vid"] + len(vids_all)
            vids_all += te_vids
            te_all.append(te)
            for m in METHODS:
                probs_all[m].append(probs[m])
        te = merge(te_all)
        probs = {m: np.concatenate(v) for m, v in probs_all.items()}
        np.savez_compressed(out / "oof_predictions.npz", **{f"p{i}": probs[m] for i, m in enumerate(METHODS)},
                            y=te["y"], frac=te["frac"], vid=te["vid"], pid=te["pid"], end=te["end"], alone=te["alone"],
                            videos=np.array([v.name for v in vids_all]))
        keep = (te["frac"] == 0) | ((te["frac"] >= 0.5) & te["alone"])
        rows = {}
        for m in METHODS:
            r = rows[m] = window_metrics(te["y"], probs[m], keep)
            r["frame_auc"] = frame_auc(vids_all, te, probs[m])
            r["detector"] = {str(t): replay_detector(vids_all, te, probs[m], t) for t in (0.5, 0.7, 0.8, 0.9, 0.95)}
            log(m, json.dumps({k: v for k, v in r.items() if k != "detector"}))
        report["cv"] = rows

    # final model: fine-tune on every video for a fixed number of epochs. In cross-validation the late epochs were
    # as good as the best ones, and a 15% hold-out has only ~6 shoplifting videos: too few to pick an epoch on.
    log("final model (fine-tuned ST-GCN on all videos)")
    allv = build(vids, a.hop_neg, a.hop_pos)
    sx, sy = synth_replay(a.synth, seed=11)
    model = train_net(load_torch(a.pretrained)[0], np.concatenate([allv["X"], sx]), np.concatenate([allv["y"], sy]),
                      allv["X"][::7], allv["y"][::7], a.epochs, 5e-4, seed=a.seed, log=log, keep_last=True)
    va = allv
    mdir = Path(a.models); mdir.mkdir(parents=True, exist_ok=True)
    meta = {"classes": CLASSES, "T": T, "trained_on": "PoseLift real CCTV poses + synthetic replay "
            "(fine-tuned from synthetic ST-GCN)", "data": info,
            "note": "DAMAGE is still learned from synthetic data only; PoseLift has no damage."}
    save(model, mdir / "stgcn.pt", meta)
    from .stgcn_np import export
    export(mdir / "stgcn.pt", mdir / "stgcn.npz")
    x1 = torch.tensor(to_model_input(va["X"][:1]))
    with torch.no_grad():
        report["latency_ms_torch"] = round(latency(lambda x: model(x), x1), 2)
    from .stgcn_np import NumpySTGCN
    npm = NumpySTGCN(mdir / "stgcn.npz")
    report["latency_ms_numpy"] = round(latency(lambda x: npm(x), to_model_input(va["X"][:1]), 100), 2)
    report["params"] = int(sum(p.numel() for p in model.parameters()))
    (out / "metrics.json").write_text(json.dumps(report, indent=1, default=str))
    if "cv" in report:
        (out / "table.md").write_text(table(report), encoding="utf-8")
        print(table(report))
    log(f"models -> {mdir}, results -> {out}")


def table(r):
    d = r["data"]
    lines = ["# Real shoplifting footage (PoseLift): classical vs deep\n",
             f"Data: **PoseLift** (WACV 2025), real ceiling CCTV of a US store, pose only. {d['videos']} videos "
             f"({d['shoplifting_videos']} with shoplifting), {d['minutes']} min, {d['frames']:,} frames at 15 fps. "
             f"5-fold cross-validation by video: every number below is on videos the model never trained on.\n",
             "## Window level (2 s windows, one person each)\n",
             "| Method | Accuracy | Balanced acc. | Conceal recall | False alarm rate | Frame AUC-ROC |",
             "|---|---|---|---|---|---|"]
    for m, x in r["cv"].items():
        fa = "n/a" if x["frame_auc"] is None else f"{x['frame_auc']:.3f}"
        lines.append(f"| {m} | {x['accuracy']:.1%} | {x['balanced_accuracy']:.1%} | {x['conceal_recall']:.1%} | "
                     f"{x['false_alarm_rate']:.1%} | {fa} |")
    lines += ["\n## What staff would see (live rule: 2 of 3 windows over the threshold, 30 s cooldown)\n",
              "| Method | Threshold | Shoplifting videos caught | False alerts / hour of normal footage |",
              "|---|---|---|---|"]
    for m, x in r["cv"].items():
        for t in ("0.7", "0.9"):
            dd = x["detector"][t]
            lines.append(f"| {m} | {t} | {dd['caught']}/{dd['shoplifting_videos']} ({dd['catch_rate']:.0%}) | "
                         f"{dd['false_alerts_per_hour']:.1f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
