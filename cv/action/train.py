"""Step 5b: train the action classifiers on the keypoint cache.

    python -m cv.action.train                         # both models
    python -m cv.action.train --model lstm --device cuda
    python -m cv.action.train --no-context            # keypoints only (ablation row)

Reads data/processed/keypoints/*.npz (from cv.action.extract). Trains on the
train split, picks the best epoch and the two clip thresholds on the val split
(20% of train clips per label if the manifest has no val split), and writes
  runs/action/lstm.pt   the LSTM
  runs/action/rf.pkl    the simple classifier (random forest on window statistics)
  runs/action/train_log.md
Test clips are never looked at here: use cv.action.evaluate for the numbers.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from cv.classical.rules import metrics
from .config import LABELS, ActionConfig
from .dataset import clip_scores, clip_timeline, decide, fit_rules, load_cache, split_windows
from .features import feature_names, flip
from .models import LSTMModel, StatsModel, save_model


def window_f1(y, p):
    return metrics([LABELS[i] for i in y], [LABELS[i] for i in p])["macro_f1"] if len(y) else 0.0


def train_lstm(Xtr, ytr, Xva, yva, cfg, device, seed, log):
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    flat = Xtr.reshape(-1, Xtr.shape[-1])
    mean, std = flat.mean(0).astype(np.float32), (flat.std(0) + 1e-3).astype(np.float32)
    m = LSTMModel(Xtr.shape[-1], cfg, mean, std, device)
    opt = torch.optim.AdamW(m.net.parameters(), lr=cfg.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs)
    counts = np.bincount(ytr, minlength=len(LABELS)).astype(float)
    w = torch.tensor(counts.sum() / np.maximum(counts, 1) / len(LABELS), dtype=torch.float32, device=device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    Xflip = np.stack([flip(x) for x in Xtr])     # mirror copies: left-handed = right-handed
    best, best_state, bad = -1.0, None, 0
    for ep in range(cfg.epochs):
        order = rng.permutation(len(Xtr))
        tot = 0.0
        for i in range(0, len(order), cfg.batch):
            idx = order[i:i + cfg.batch]
            use_flip = rng.random(len(idx)) < 0.5
            xb = np.where(use_flip[:, None, None], Xflip[idx], Xtr[idx])
            xb = xb + rng.normal(0, 0.01, xb.shape).astype(np.float32)        # small keypoint jitter
            loss = loss_fn(m.logits(xb, train=True), torch.from_numpy(ytr[idx]).long().to(device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.net.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach()) * len(idx)
        sched.step()
        f1 = window_f1(yva, m.predict_proba(Xva).argmax(1)) if len(yva) else -float(tot)
        if f1 > best:
            best, bad = f1, 0
            best_state = {k: v.detach().clone() for k, v in m.net.state_dict().items()}
        else:
            bad += 1
        if ep % 5 == 0 or ep == cfg.epochs - 1:
            log(f"    epoch {ep:3d}  loss {tot / max(len(Xtr), 1):.4f}  val window macro F1 {f1:.3f}")
        if len(yva) and bad >= cfg.patience:
            log(f"    early stop at epoch {ep} (best val window macro F1 {best:.3f})")
            break
    m.net.load_state_dict(best_state)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="data/processed/keypoints")
    ap.add_argument("--model", choices=["lstm", "rf", "both"], default="both")
    ap.add_argument("--out", default="runs/action")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--no-context", action="store_true", help="keypoints only, no Step 4 held/bag signals")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    cfg = ActionConfig()
    cfg.use_context = not a.no_context
    if a.epochs:
        cfg.epochs = a.epochs
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(s):
        print(s)
        lines.append(s)

    clips = load_cache(a.cache, cfg, seed=a.seed)
    if not clips:
        raise SystemExit(f"no .npz files in {a.cache}; run python -m cv.action.extract first")
    for s in ("train", "val", "test"):
        sel = [c for c in clips if c["split"] == s]
        log(f"{s:5s}: {len(sel)} clips (" + ", ".join(f"{l}={sum(c['label'] == l for c in sel)}" for l in LABELS) + ")")
    Xtr, ytr = split_windows(clips, "train", cfg)
    Xva, yva = split_windows(clips, "val", cfg)
    log(f"windows: train {len(Xtr)} {np.bincount(ytr, minlength=3).tolist()}, "
        f"val {len(Xva)} {np.bincount(yva, minlength=3).tolist()}  (normal, pick, conceal); "
        f"{Xtr.shape[1] if len(Xtr) else 0} steps x {len(feature_names(cfg))} features")
    if not len(Xtr) or len(set(ytr.tolist())) < 2:
        raise SystemExit("need training windows from at least two labels")

    device = a.device
    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    val_clips = [c for c in clips if c["split"] == "val"] or [c for c in clips if c["split"] == "train"]
    kinds = ["lstm", "rf"] if a.model == "both" else [a.model]
    suffix = "" if cfg.use_context else "_nocontext"
    for kind in kinds:
        t0 = time.time()
        log(f"\n## {kind}{suffix}")
        if kind == "lstm":
            m = train_lstm(Xtr, ytr, Xva, yva, cfg, device, a.seed, log)
        else:
            m = StatsModel(a.seed).fit(Xtr, ytr)
        if len(yva):
            log(f"  val window macro F1: {window_f1(yva, m.predict_proba(Xva).argmax(1)):.3f}")
        scored = [(clip_scores(clip_timeline(c, m, cfg)), c["label"]) for c in val_clips]
        rules = fit_rules(scored, cfg.clip_rules)
        mv = metrics([y for _, y in scored], [decide(s, rules) for s, _ in scored])
        log(f"  clip thresholds (fitted on {'val' if val_clips[0]['split'] == 'val' else 'train'}): {rules}")
        log(f"  val clips: accuracy {mv['accuracy']:.3f}, macro F1 {mv['macro_f1']:.3f}")
        path = out / (f"{kind}{suffix}." + ("pt" if kind == "lstm" else "pkl"))
        save_model(path, m, cfg, feature_names(cfg), rules, {"trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                                            "cache": str(a.cache)})
        log(f"  saved {path} ({time.time() - t0:.0f} s)")
    (out / f"train_log{suffix}.md").write_text("# Step 5 training log\n\n```\n" + "\n".join(lines) + "\n```\n")


if __name__ == "__main__":
    main()
