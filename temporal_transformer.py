"""
Temporal Transformer encoder (pre-norm).

Positional encoding (Reviewer issue 7): a LEARNABLE temporal position
embedding P in R^{T x 128} (T = 16 for clips, 32 for whole-video sampling), initialised from a truncated normal
(std 0.02), is added to the projected frame features before the encoder.
use_pe=False switches it off for the "no PE" ablation.
"""

import torch
import torch.nn as nn

from config import EMBED_DIM, CLIP_LENGTH, NUM_HEADS, NUM_LAYERS, MLP_RATIO, DROPOUT


class TemporalTransformer(nn.Module):

    def __init__(self, num_layers=NUM_LAYERS, num_heads=NUM_HEADS,
                 use_pe=True, dropout=DROPOUT, max_len=CLIP_LENGTH):

        super().__init__()

        assert EMBED_DIM % num_heads == 0, "EMBED_DIM must be divisible by num_heads"

        self.use_pe = use_pe

        if use_pe:
            self.position_embedding = nn.Parameter(torch.zeros(1, max_len, EMBED_DIM))
            nn.init.trunc_normal_(self.position_embedding, std=0.02)

        self.dropout = nn.Dropout(dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=EMBED_DIM,
            nhead=num_heads,
            dim_feedforward=int(EMBED_DIM * MLP_RATIO),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers,
                                             enable_nested_tensor=False)

        self.norm = nn.LayerNorm(EMBED_DIM)

    def forward(self, x):

        B, T, C = x.shape

        if self.use_pe:
            x = x + self.position_embedding[:, :T, :]

        x = self.dropout(x)
        x = self.encoder(x)

        return self.norm(x)
