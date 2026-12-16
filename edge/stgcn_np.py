"""ST-GCN inference in plain NumPy (no PyTorch): for small servers and edge boxes.

    python -m edge.stgcn_np export models/stgcn.pt        # -> models/stgcn.npz (+ checks it matches PyTorch)

Same maths as edge/stgcn.py in eval mode (BatchNorm folded into scale/shift, dropout off).
The exported file is about 2 MB and inference on one 2 s window takes a few milliseconds on one CPU core.
"""
import json
import sys
from pathlib import Path

import numpy as np


def _bn(x, p, prefix, axis):
    shape = [1] * x.ndim
    shape[axis] = -1
    return x * p[f"{prefix}.scale"].reshape(shape) + p[f"{prefix}.shift"].reshape(shape)


def _conv1x1(x, w, b, stride=1):
    """x (n, c, t, v), w (o, c, 1, 1)."""
    if stride > 1:
        x = x[:, :, ::stride]
    return np.einsum("nctv,oc->notv", x, w[:, :, 0, 0], optimize=True) + b[None, :, None, None]


def _tconv(x, w, b, stride):
    """Temporal conv, kernel (kt, 1), padding (kt-1)/2. x (n, c, t, v), w (o, c, kt, 1)."""
    kt = w.shape[2]
    pad = (kt - 1) // 2
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (0, 0)))
    t_out = (x.shape[2] + 2 * pad - kt) // stride + 1
    cols = np.stack([xp[:, :, k:k + stride * (t_out - 1) + 1:stride] for k in range(kt)], 2)   # n c kt t v
    return np.einsum("ncktv,ock->notv", cols, w[..., 0], optimize=True) + b[None, :, None, None]


class NumpySTGCN:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        self.p = {k: z[k] for k in z.files if k != "__config__"}
        self.config = json.loads(str(z["__config__"]))
        self.meta = self.config.pop("meta", {})

    def __call__(self, x):
        """x (n, c=3, t, v, m=1) float32 -> logits (n, classes)."""
        p, cfg = self.p, self.config
        n, c, t, v, m = x.shape
        x = x.transpose(0, 4, 3, 1, 2).reshape(n * m, v * c, t)
        x = _bn(x, p, "data_bn", 1)
        x = x.reshape(n, m, v, c, t).transpose(0, 1, 3, 4, 2).reshape(n * m, c, t, v)
        A = p["A"]
        for i, stride in enumerate(cfg["strides"]):
            pre = f"blocks.{i}"
            a = A * p.get(f"importance.{i}", 1.0)
            y = _conv1x1(x, p[f"{pre}.gcn.conv.weight"], p[f"{pre}.gcn.conv.bias"])
            K = A.shape[0]
            y = y.reshape(y.shape[0], K, -1, y.shape[2], y.shape[3])
            y = np.einsum("nkctv,kvw->nctw", y, a, optimize=True)
            y = np.maximum(_bn(y, p, f"{pre}.tcn.0", 1), 0)
            y = _tconv(y, p[f"{pre}.tcn.2.weight"], p[f"{pre}.tcn.2.bias"], stride)
            y = _bn(y, p, f"{pre}.tcn.3", 1)
            if i == 0:
                res = 0.0
            elif f"{pre}.res.0.weight" in p:
                res = _bn(_conv1x1(x, p[f"{pre}.res.0.weight"], p[f"{pre}.res.0.bias"], stride), p, f"{pre}.res.1", 1)
            else:
                res = x
            x = np.maximum(y + res, 0)
        x = x.mean(axis=(2, 3)).reshape(n, m, -1).mean(1)
        return x @ p["fc.weight"][:, :, 0, 0].T + p["fc.bias"]


def load(path):
    m = NumpySTGCN(path)
    return m, m.meta


def export(pt_path, out_path=None):
    import torch

    from .stgcn import load as load_torch
    model, meta = load_torch(pt_path)
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    out = {"A": sd["A"]}
    for k, v in sd.items():
        if k.endswith(".running_mean"):
            pre = k[: -len(".running_mean")]
            scale = sd[f"{pre}.weight"] / np.sqrt(sd[f"{pre}.running_var"] + 1e-5)
            out[f"{pre}.scale"] = scale.astype(np.float32)
            out[f"{pre}.shift"] = (sd[f"{pre}.bias"] - sd[f"{pre}.running_mean"] * scale).astype(np.float32)
        elif "conv" in k or k.startswith("fc.") or ".res.0." in k or ".tcn.2." in k or k.startswith("importance."):
            out[k] = v.astype(np.float32)
    cfg = dict(model.config, meta=meta)
    out_path = Path(out_path or Path(pt_path).with_suffix(".npz"))
    np.savez_compressed(out_path, __config__=np.array(json.dumps(cfg, default=str)), **out)
    x = np.random.default_rng(0).normal(size=(8, 3, 30, 17, 1)).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.tensor(x)).numpy()
    got = NumpySTGCN(out_path)(x)
    diff = float(np.abs(ref - got).max())
    print(f"wrote {out_path} ({out_path.stat().st_size // 1024} KB); max |torch - numpy| = {diff:.2e}")
    assert diff < 1e-3, diff
    return out_path


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "export":
        export(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        print(__doc__)
