"""The two Step 5 classifiers. Both take windows of shape (n, W, F) and return
P(normal), P(pick), P(conceal) for each window.

* LSTM: reads the window step by step, so it can learn ORDER (hand goes to the
  shelf, then to the pocket, then stays there). This is the deep model.
* Simple classifier: a random forest on summary numbers of each window (mean,
  spread, min, max, change from first to last step of every feature). It sees
  how far and how fast the hands moved but not the order. This is the "simple
  classifier" of the plan and a fair middle row between the classical rules
  and the LSTM.
"""
import pickle

import numpy as np

from .config import LABELS


def window_stats(X):
    """(n, W, F) -> (n, 5F): mean, std, min, max, last minus first."""
    return np.concatenate([X.mean(1), X.std(1), X.min(1), X.max(1), X[:, -1] - X[:, 0]], axis=1)


def _torch():
    import torch
    from torch import nn

    class LSTMNet(nn.Module):
        def __init__(self, n_in, hidden, layers, dropout, n_out=len(LABELS)):
            super().__init__()
            self.lstm = nn.LSTM(n_in, hidden, layers, batch_first=True,
                                dropout=dropout if layers > 1 else 0.0)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_out))

        def forward(self, x):                     # x: (batch, W, F), already standardised
            y, (h, _) = self.lstm(x)
            return self.head(torch.cat([h[-1], y.mean(1)], dim=1))   # last state + average over time

    return torch, LSTMNet


class LSTMModel:
    kind = "lstm"

    def __init__(self, n_in, cfg, mean=None, std=None, device="cpu"):
        torch, LSTMNet = _torch()
        self.torch, self.cfg, self.device = torch, cfg, device
        self.net = LSTMNet(n_in, cfg.hidden, cfg.layers, cfg.dropout).to(device)
        self.mean = np.zeros(n_in, np.float32) if mean is None else mean
        self.std = np.ones(n_in, np.float32) if std is None else std

    def _x(self, X):
        return self.torch.from_numpy(((X - self.mean) / self.std).astype(np.float32)).to(self.device)

    def logits(self, X, train=False):
        self.net.train(train)
        return self.net(self._x(X))

    def predict_proba(self, X, batch=512):
        torch = self.torch
        self.net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(X), batch):
                out.append(torch.softmax(self.net(self._x(X[i:i + batch])), 1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, len(LABELS)))

    def state(self):
        return {"net": {k: v.cpu() for k, v in self.net.state_dict().items()}, "mean": self.mean, "std": self.std}


class StatsModel:
    kind = "rf"

    def __init__(self, seed=0):
        from sklearn.ensemble import RandomForestClassifier
        self.clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced",
                                          n_jobs=-1, random_state=seed)

    def fit(self, X, y):
        self.clf.fit(window_stats(X), y)
        return self

    def predict_proba(self, X):
        p = np.zeros((len(X), len(LABELS)))
        if len(X):
            p[:, self.clf.classes_] = self.clf.predict_proba(window_stats(X))
        return p


def save_model(path, model, cfg, feature_names, clip_rules, extra=None):
    blob = {"kind": model.kind, "cfg": cfg.to_dict(), "feature_names": feature_names,
            "clip_rules": clip_rules, "labels": LABELS, **(extra or {})}
    if model.kind == "lstm":
        import torch
        blob.update(model.state())
        torch.save(blob, path)
    else:
        blob["model"] = model
        with open(path, "wb") as f:
            pickle.dump(blob, f)


def load_model(path, device="cpu"):
    """Returns (model, blob). Only load files you made yourself: both formats can run code."""
    from .config import ActionConfig
    if str(path).endswith(".pt"):
        import torch
        blob = torch.load(path, map_location=device, weights_only=False)
        cfg = ActionConfig(**blob["cfg"])
        m = LSTMModel(len(blob["feature_names"]), cfg, blob["mean"], blob["std"], device)
        m.net.load_state_dict(blob["net"])
        return m, blob
    with open(path, "rb") as f:
        blob = pickle.load(f)
    return blob["model"], blob
