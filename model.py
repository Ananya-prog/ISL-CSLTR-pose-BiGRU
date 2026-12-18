"""
Full trainable model, with switches for every ablation in the paper.

    projection (trainable)  : Linear(D_backbone -> 128) + LayerNorm + GELU + Dropout
    temporal                : "transformer" | "lstm" | "bigru" | "tcn" | "stgcn"
    pooling                 : "attention"   | "mean"
    head                    : "residual"    | "linear"
    use_pe                  : learnable temporal position embedding on/off
    center                  : subtract per-clip temporal mean of the features
"""

import torch
import torch.nn as nn

from config import EMBED_DIM, NUM_HEADS, NUM_LAYERS, DROPOUT

from temporal_transformer import TemporalTransformer
from attention_pooling import AttentionPooling
from mlp_head import ResidualMLPHead


class LSTMTemporal(nn.Module):
    """Single-layer unidirectional LSTM baseline, 128 hidden units."""

    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(EMBED_DIM, EMBED_DIM, num_layers=1, batch_first=True)

    def forward(self, x):
        out, _ = self.lstm(x)
        return out


class BiGRUTemporal(nn.Module):
    """Bidirectional GRU baseline, 2 x 64 hidden units -> 128."""

    def __init__(self, dropout=0.0):
        super().__init__()
        self.gru = nn.GRU(EMBED_DIM, EMBED_DIM // 2, num_layers=2, batch_first=True,
                          bidirectional=True, dropout=dropout)

    def forward(self, x):
        out, _ = self.gru(x)
        return out


class TCNTemporal(nn.Module):
    """Temporal CNN baseline: 3 residual dilated 1-D conv blocks (k=5, d=1,2,4)."""

    def __init__(self, dropout=0.0):
        super().__init__()
        self.blocks = nn.ModuleList()
        for d in (1, 2, 4):
            self.blocks.append(nn.ModuleDict({
                "conv": nn.Conv1d(EMBED_DIM, EMBED_DIM, 5, padding=2 * d, dilation=d),
                "norm": nn.LayerNorm(EMBED_DIM),
                "drop": nn.Dropout(dropout)}))

    def forward(self, x):
        for b in self.blocks:
            y = b["conv"](x.transpose(1, 2)).transpose(1, 2)
            x = x + b["drop"](nn.functional.gelu(b["norm"](y)))
        return x


# ---------------------------------------------------------------- ST-GCN baseline
POSE_EDGES = [(0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10), (11, 12),
              (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19), (12, 14), (14, 16),
              (16, 18), (16, 20), (16, 22), (18, 20), (11, 23), (12, 24), (23, 24)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
              (17, 18), (18, 19), (19, 20)]
N_NODES = 25 + 21 + 21   # pose 0-24, left hand 25-45, right hand 46-66


def skeleton_adjacency():
    A = torch.eye(N_NODES)
    edges = list(POSE_EDGES)
    edges += [(25 + a, 25 + b) for a, b in HAND_EDGES]
    edges += [(46 + a, 46 + b) for a, b in HAND_EDGES]
    edges += [(15, 25), (16, 46)]          # pose wrists to hand wrists
    for a, b in edges:
        A[a, b] = A[b, a] = 1.0
    d = A.sum(1).pow(-0.5)
    return d[:, None] * A * d[None, :]


class STGCNBlock(nn.Module):

    def __init__(self, cin, cout, A, dropout):
        super().__init__()
        self.register_buffer("A", A)
        self.edge_importance = nn.Parameter(torch.ones_like(A))
        self.gcn = nn.Conv2d(cin, cout, 1)
        self.tcn = nn.Sequential(nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                                 nn.Conv2d(cout, cout, (9, 1), padding=(4, 0)),
                                 nn.BatchNorm2d(cout), nn.Dropout(dropout))
        self.res = nn.Identity() if cin == cout else nn.Sequential(nn.Conv2d(cin, cout, 1), nn.BatchNorm2d(cout))

    def forward(self, x):                       # x: [B, C, T, V]
        y = self.gcn(x)
        y = torch.einsum("bctv,vw->bctw", y, self.A * self.edge_importance)
        return torch.relu(self.tcn(y) + self.res(x))


class STGCNTemporal(nn.Module):
    """Spatial-temporal graph convolution (Yan et al., 2018) over the MediaPipe skeleton.
    Uses position (x, y) and velocity (dx, dy) of the 67 landmarks as 4 node channels;
    nodes are averaged after the last block, giving a 128-d vector per time step."""

    def __init__(self, velocity=True, dropout=0.0):
        super().__init__()
        self.velocity = velocity
        cin = 4 if velocity else 2
        A = skeleton_adjacency()
        self.data_bn = nn.BatchNorm1d(cin * N_NODES)
        self.blocks = nn.ModuleList([STGCNBlock(cin, 64, A, dropout), STGCNBlock(64, 64, A, dropout),
                                     STGCNBlock(64, EMBED_DIM, A, dropout)])

    def forward(self, x):                       # x: [B, T, D] raw feature vector
        B, T, _ = x.shape
        pos = x[..., :134].reshape(B, T, N_NODES, 2)
        feats = [pos]
        if self.velocity:
            feats.append(x[..., 136:270].reshape(B, T, N_NODES, 2))
        h = torch.cat(feats, -1)                # [B, T, V, C]
        C = h.shape[-1]
        h = self.data_bn(h.permute(0, 2, 3, 1).reshape(B, N_NODES * C, T))
        h = h.reshape(B, N_NODES, C, T).permute(0, 2, 3, 1)   # [B, C, T, V]
        for blk in self.blocks:
            h = blk(h)
        return h.mean(-1).transpose(1, 2)       # [B, T, 128]


class MeanPooling(nn.Module):

    def forward(self, x):
        return x.mean(dim=1), None


class ISLTransformer(nn.Module):

    def __init__(self, in_dim, num_classes,
                 temporal="transformer", pooling="attention", head="residual",
                 use_pe=True, num_layers=NUM_LAYERS, num_heads=NUM_HEADS,
                 dropout=DROPOUT, center=False, max_len=16):

        super().__init__()

        self.config = dict(in_dim=in_dim, num_classes=num_classes,
                           temporal=temporal, pooling=pooling, head=head,
                           use_pe=use_pe, num_layers=num_layers,
                           num_heads=num_heads, dropout=dropout, center=center,
                           max_len=max_len)

        # center=True subtracts each clip's temporal mean feature, removing
        # static appearance (signer, clothing, background) and keeping motion.
        self.center = center

        self.projection = nn.Sequential(
            nn.Linear(in_dim, EMBED_DIM),
            nn.LayerNorm(EMBED_DIM),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        if temporal == "transformer":
            self.temporal = TemporalTransformer(num_layers, num_heads, use_pe, dropout, max_len)
        elif temporal == "lstm":
            self.temporal = LSTMTemporal()
        elif temporal == "bigru":
            self.temporal = BiGRUTemporal(dropout)
        elif temporal == "tcn":
            self.temporal = TCNTemporal(dropout)
        elif temporal == "stgcn":
            # graph input is built from the raw keypoints, so the linear projection is bypassed
            self.projection = nn.Identity()
            self.temporal = STGCNTemporal(velocity=in_dim >= 270, dropout=dropout)
        else:
            raise ValueError(temporal)

        self.pooling = AttentionPooling() if pooling == "attention" else MeanPooling()

        if head == "residual":
            self.classifier = ResidualMLPHead(num_classes, dropout)
        else:
            self.classifier = nn.Linear(EMBED_DIM, num_classes)

    def forward(self, features, return_attention=False):

        if self.center:
            features = features - features.mean(dim=1, keepdim=True)

        x = self.projection(features)
        x = self.temporal(x)
        x, attention = self.pooling(x)
        logits = self.classifier(x)

        if return_attention:
            return logits, attention

        return logits


def count_parameters(model):
    """Parameter count per component (all trainable)."""
    parts = {name: sum(p.numel() for p in m.parameters())
             for name, m in model.named_children()}
    parts["total_trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return parts


if __name__ == "__main__":

    m = ISLTransformer(in_dim=1280, num_classes=97)
    print(m(torch.randn(8, 16, 1280)).shape)
    for k, v in count_parameters(m).items():
        print(f"{k:16s} {v:,}")
