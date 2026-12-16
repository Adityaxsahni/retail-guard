"""ST-GCN (Yan, Xiong & Lin, AAAI 2018: "Spatial Temporal Graph Convolutional
Networks for Skeleton-Based Action Recognition"), small version for edge CPUs.

Input  x: (N, C=3, T, V=17, M=1)   x, y, confidence of COCO-17 keypoints
Output   : (N, 3) logits for NORMAL, CONCEALMENT, DAMAGE

Graph: COCO-17 bones + self loops, "spatial" partition strategy (3 subsets per
node: itself, neighbours closer to the centre, neighbours farther away),
learnable edge-importance masks. Blocks: graph conv (1x1 conv into K*C
channels, then sum_k A_k) -> temporal conv (9x1) -> residual.
Default width 32-64-128 (~0.4 M parameters) instead of the paper's 64-256,
so it runs at hundreds of windows/s on a laptop CPU.

Also here: the LSTM baseline (same input) used in the comparison table.
"""
import numpy as np
import torch
from torch import nn

from .skeleton import CENTER, EDGES, V


# ---------------------------------------------------------------- graph
def hop_distance(n, edges, max_hop=1):
    A = np.zeros((n, n))
    for i, j in edges:
        A[i, j] = A[j, i] = 1
    hop = np.full((n, n), np.inf)
    mats = [np.linalg.matrix_power(A + np.eye(n), d) for d in range(max_hop + 1)]
    for d in range(max_hop, -1, -1):
        hop[mats[d] > 0] = d
    return hop


def normalize_digraph(A):
    deg = A.sum(0)
    Dn = np.zeros_like(A)
    nz = deg > 0
    Dn[nz, nz] = 1.0 / deg[nz]
    return A @ Dn


def spatial_adjacency(n=V, edges=EDGES, center=CENTER, max_hop=1):
    hop = hop_distance(n, edges, max_hop)
    adj = np.zeros((n, n))
    for d in range(max_hop + 1):
        adj[hop == d] = 1
    adj = normalize_digraph(adj)
    parts = []
    for d in range(max_hop + 1):
        root, close, far = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                if hop[j, i] == d:
                    if hop[j, center] == hop[i, center]:
                        root[j, i] = adj[j, i]
                    elif hop[j, center] > hop[i, center]:
                        close[j, i] = adj[j, i]
                    else:
                        far[j, i] = adj[j, i]
        parts += [root] if d == 0 else [root + close, far]
    return np.stack(parts).astype(np.float32)          # (K=3, V, V)


# ---------------------------------------------------------------- layers
class GraphConv(nn.Module):
    def __init__(self, cin, cout, K):
        super().__init__()
        self.K = K
        self.conv = nn.Conv2d(cin, cout * K, 1)

    def forward(self, x, A):
        n, kc, t, v = (x := self.conv(x)).shape
        x = x.view(n, self.K, kc // self.K, t, v)
        return torch.einsum("nkctv,kvw->nctw", x, A).contiguous()


class STGCNBlock(nn.Module):
    def __init__(self, cin, cout, K, kt=9, stride=1, dropout=0.1, residual=True):
        super().__init__()
        self.gcn = GraphConv(cin, cout, K)
        self.tcn = nn.Sequential(nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                 nn.Conv2d(cout, cout, (kt, 1), (stride, 1), ((kt - 1) // 2, 0)),
                                 nn.BatchNorm2d(cout), nn.Dropout(dropout, inplace=True))
        if not residual:
            self.res = lambda x: 0
        elif cin == cout and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, A):
        return self.relu(self.tcn(self.gcn(x, A)) + self.res(x))


class STGCN(nn.Module):
    def __init__(self, num_classes=3, in_channels=3, widths=(32, 32, 64, 64, 128, 128), strides=(1, 1, 2, 1, 2, 1),
                 dropout=0.1, edge_importance=True):
        super().__init__()
        A = torch.tensor(spatial_adjacency())
        self.register_buffer("A", A)
        K = A.shape[0]
        self.data_bn = nn.BatchNorm1d(in_channels * V)
        chans = [in_channels] + list(widths)
        self.blocks = nn.ModuleList(
            STGCNBlock(chans[i], chans[i + 1], K, stride=strides[i], dropout=dropout, residual=i > 0)
            for i in range(len(widths)))
        self.importance = nn.ParameterList(nn.Parameter(torch.ones_like(A)) for _ in self.blocks) \
            if edge_importance else [1] * len(self.blocks)
        self.fc = nn.Conv2d(widths[-1], num_classes, 1)
        self.config = {"num_classes": num_classes, "in_channels": in_channels, "widths": list(widths),
                       "strides": list(strides), "dropout": dropout, "edge_importance": edge_importance}

    def forward(self, x):
        n, c, t, v, m = x.shape
        x = x.permute(0, 4, 3, 1, 2).contiguous().view(n * m, v * c, t)
        x = self.data_bn(x)
        x = x.view(n, m, v, c, t).permute(0, 1, 3, 4, 2).contiguous().view(n * m, c, t, v)
        for blk, imp in zip(self.blocks, self.importance):
            x = blk(x, self.A * imp)
        x = nn.functional.avg_pool2d(x, x.shape[2:]).view(n, m, -1, 1, 1).mean(1)
        return self.fc(x).view(n, -1)


class LSTMBaseline(nn.Module):
    """2-layer LSTM over flattened keypoints per frame (Step 5 style)."""

    def __init__(self, num_classes=3, in_channels=3, hidden=96, layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(in_channels * V, hidden, layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden, num_classes)
        self.config = {"num_classes": num_classes, "in_channels": in_channels, "hidden": hidden, "layers": layers,
                       "dropout": dropout}

    def forward(self, x):
        n, c, t, v, m = x.shape
        x = x[..., 0].permute(0, 2, 3, 1).reshape(n, t, v * c)
        out, _ = self.lstm(x)
        return self.fc(out[:, -1])


MODELS = {"stgcn": STGCN, "lstm": LSTMBaseline}


def save(model, path, meta):
    torch.save({"arch": "stgcn" if isinstance(model, STGCN) else "lstm", "config": model.config,
                "state_dict": model.state_dict(), "meta": meta}, path)


def load(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = MODELS[ck["arch"]](**ck["config"])
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck.get("meta", {})
