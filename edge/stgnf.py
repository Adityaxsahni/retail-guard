"""STG-NF (Hirschorn & Avidan, ICCV 2023): normalizing flows for human pose anomaly detection.

STG-NF is the best of the three published models on PoseLift (AUC-ROC 67.5 in
the PoseLift paper). It learns the probability density of NORMAL pose
sequences with an invertible flow whose coupling layers are small spatio-temporal
graph convolutions. A window that the flow finds unlikely (high negative
log-likelihood) is an anomaly. It is tiny (about 6 000 parameters).

We do not copy its code (licence CC BY-NC 4.0, non-commercial). Get it with
`bash scripts/get_stgnf.sh`, which clones https://github.com/orhir/STG-NF into
third_party/STG-NF (git-ignored, includes the authors' pretrained checkpoints),
or set STGNF_DIR. This module adapts our COCO-17 windows to its input, loads
the pretrained ShanghaiTech checkpoint and fine-tunes it on PoseLift in two ways:

  * unsupervised (the paper's protocol): fit the density of normal windows only;
  * supervised (the authors' UBnormal mode): normal windows pulled to the
    prior at +R, shoplifting windows pushed to the prior at -R.

anomaly score = negative log-likelihood under the NORMAL prior (bits per dim).
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
STGNF_DIR = Path(os.environ.get("STGNF_DIR", ROOT / "third_party" / "STG-NF"))
SEG_LEN = 24
# COCO-17 -> the 18-point OpenPose order STG-NF uses (adds a neck = mean of the shoulders)
_ORDER18 = [0, 17, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3]
MODEL_ARGS = dict(pose_shape=(2, SEG_LEN, 18), hidden_channels=0, K=8, L=1, R=3.0, actnorm_scale=1.0,
                  flow_permutation="permute", flow_coupling="affine", LU_decomposed=True, learn_top=False,
                  edge_importance=False, temporal_kernel_size=None, strategy="uniform", max_hops=8, device="cpu")


def _import():
    if not (STGNF_DIR / "models" / "STG_NF" / "model_pose.py").is_file():
        raise SystemExit(f"STG-NF code not found in {STGNF_DIR}: run `bash scripts/get_stgnf.sh` (or set STGNF_DIR)")
    if str(STGNF_DIR) not in sys.path:
        sys.path.insert(0, str(STGNF_DIR))
    from models.STG_NF.model_pose import STG_NF   # noqa: E402  (STG-NF's own package layout)
    return STG_NF


def load_checkpoint(path):
    import argparse as _ap
    torch.serialization.add_safe_globals([_ap.Namespace])    # their checkpoints store args; still weights-only
    return torch.load(path, map_location="cpu", weights_only=True)


def build(pretrained="ShanghaiTech_85_9", R=3.0):
    STG_NF = _import()
    m = STG_NF(**{**MODEL_ARGS, "R": R})
    if pretrained:
        p = Path(pretrained)
        if not p.is_file():
            p = STGNF_DIR / "checkpoints" / f"{pretrained}.tar"
        m.load_state_dict(load_checkpoint(p)["state_dict"])
        m.set_actnorm_init()
    return m


def to_input(windows):
    """(N, T>=24, 17, 3) pixel windows -> (N, 2, 24, 18) as STG-NF normalises them
    (per window: subtract the mean x, y; divide by the std of y; last 24 frames)."""
    w = np.asarray(windows, np.float32)[:, -SEG_LEN:]
    neck = 0.5 * (w[:, :, 5] + w[:, :, 6])
    w = np.concatenate([w, neck[:, :, None]], 2)[:, :, _ORDER18]
    xy = w[..., :2].copy()
    ok = w[..., 2] > 0
    # missing joints: copy the window mean so they do not look like a pose at (0, 0)
    mean = np.array([xy[i][ok[i]].mean(0) if ok[i].any() else np.zeros(2) for i in range(len(xy))], np.float32)
    xy[~ok] = np.repeat(mean[:, None, None, :], SEG_LEN * 18, 1).reshape(xy.shape)[~ok]
    xy = xy - xy.mean(axis=(1, 2), keepdims=True)
    sd = xy[..., 1].std(axis=(1, 2))[:, None, None, None]
    xy = xy / np.where(sd > 1e-6, sd, 1.0)
    return np.ascontiguousarray(xy.transpose(0, 3, 1, 2))


def _augment(x, rng):
    """Their training augmentations: horizontal flip and small shear."""
    x = x.copy()
    flip = rng.random(len(x)) < 0.5
    x[flip, 0] *= -1
    sh = rng.uniform(-0.1, 0.1, (len(x), 2)).astype(np.float32)
    x0, x1 = x[:, 0].copy(), x[:, 1].copy()
    x[:, 0] = x0 + sh[:, 0, None, None] * x1
    x[:, 1] = x1 + sh[:, 1, None, None] * x0
    return x


def nll(model, X, bs=1024):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.tensor(X[i:i + bs])
            _, n = model(xb, label=torch.ones(len(xb)), score=1)
            out.append(n.numpy().reshape(-1))
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def fit(model, X, y=None, epochs=8, lr=5e-4, bs=256, seed=0, log=print):
    """Unsupervised (y None: X are normal windows) or supervised (y 0/1 -> labels +1/-1)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adamax(model.parameters(), lr=lr, weight_decay=5e-5)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, 0.99)
    lab = np.ones(len(X), np.int64) if y is None else np.where(np.asarray(y) == 1, -1, 1)
    if y is not None:      # balance: repeat the (few) shoplifting windows
        pos = np.where(lab == -1)[0]
        rep = max(1, int((lab == 1).sum() / max(len(pos), 1) / 4))
        idx_all = np.concatenate([np.arange(len(X))] + [pos] * (rep - 1))
    else:
        idx_all = np.arange(len(X))
    for ep in range(epochs):
        model.train()
        idx = rng.permutation(idx_all)
        tot = n = 0
        for i in range(0, len(idx), bs):
            b = idx[i:i + bs]
            xb = torch.tensor(_augment(X[b], rng))
            _, l = model(xb, label=torch.tensor(lab[b]), score=1)
            loss = l.mean()
            if not torch.isfinite(loss):
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 100)
            opt.step()
            tot += loss.item() * len(b); n += len(b)
        sched.step()
        log(f"    stg-nf epoch {ep + 1}/{epochs}  nll {tot / max(n, 1):.3f}")
    model.eval()
    return model


def main(argv=None):
    """Paper protocol on PoseLift: train on Train/ (normal only), AUC-ROC on Test/."""
    from . import poselift
    from .train_real import T
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--data", default=str(poselift.DEFAULT_DIR))
    ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args(argv)
    vids = poselift.load_all(a.data)
    from sklearn.metrics import roc_auc_score
    tr = [w for v in vids if v.split == "Train" for t in v.tracks for w in poselift.windows(t, T, 6)]
    Xtr = to_input([w[0] for w in tr])
    for name, epochs in (("pretrained ShanghaiTech, no fine-tuning", 0), ("fine-tuned on PoseLift Train", a.epochs)):
        m = build()
        if epochs:
            fit(m, Xtr, epochs=epochs)
        S, L = [], []
        for v in vids:
            if v.split != "Test":
                continue
            s = np.full(v.n_frames, -np.inf, np.float32)
            for t in v.tracks:
                ws = poselift.windows(t, T, 1)
                if not ws:
                    continue
                sc = nll(m, to_input([w[0] for w in ws]))
                for (_, _, _, e, _), x in zip(ws, sc):
                    a0 = max(0, e - SEG_LEN + 1)
                    s[a0:e + 1] = np.maximum(s[a0:e + 1], x)
            s[~np.isfinite(s)] = np.nanmin(s[np.isfinite(s)]) if np.isfinite(s).any() else 0
            S.append(s); L.append(v.labels)
        print(f"STG-NF {name}: frame AUC-ROC on PoseLift Test = {roc_auc_score(np.concatenate(L), np.concatenate(S)):.4f}")


if __name__ == "__main__":
    main()
