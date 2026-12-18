import torch
import torch.nn as nn

from config import (
    EMBED_DIM,
    CLIP_LENGTH
)


class AttentionPooling(nn.Module):

    def __init__(self):

        super().__init__()

        # ====================================================
        # Feature Normalization
        # ====================================================

        self.norm = nn.LayerNorm(
            EMBED_DIM
        )

        # ====================================================
        # Temporal Attention Scorer
        # ====================================================

        self.attention = nn.Sequential(

            nn.Linear(
                EMBED_DIM,
                EMBED_DIM // 2
            ),

            nn.GELU(),

            nn.Dropout(0.10),

            nn.Linear(
                EMBED_DIM // 2,
                1
            )
        )

        # Softmax across temporal dimension
        self.softmax = nn.Softmax(
            dim=1
        )

    # ========================================================

    def forward(self, x):

        """
        Input:
            x : [B, T, EMBED_DIM]

        Output:
            pooled  : [B, EMBED_DIM]
            weights  : [B, T]
        """

        # ----------------------------------------------------
        # Normalize Features
        # ----------------------------------------------------

        x = self.norm(x)

        # ----------------------------------------------------
        # Calculate Attention Scores
        # ----------------------------------------------------

        scores = self.attention(x)

        # [B, T, 1]

        # ----------------------------------------------------
        # Normalize Attention Weights
        # ----------------------------------------------------

        weights = self.softmax(scores)

        # [B, T, 1]

        # ----------------------------------------------------
        # Weighted Temporal Aggregation
        # ----------------------------------------------------

        pooled = torch.sum(
            weights * x,
            dim=1
        )

        # [B, EMBED_DIM]

        return pooled, weights.squeeze(-1)


# ============================================================
# TESTING
# ============================================================

if __name__ == "__main__":

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = AttentionPooling().to(device)

    model.eval()

    # --------------------------------------------------------
    # Dummy Input
    # --------------------------------------------------------

    dummy = torch.randn(
        4,
        CLIP_LENGTH,
        EMBED_DIM
    ).to(device)

    # --------------------------------------------------------
    # Forward Pass
    # --------------------------------------------------------

    with torch.no_grad():

        pooled, weights = model(dummy)

    # ========================================================
    # Results
    # ========================================================

    print("\n" + "=" * 60)
    print("Attention Pooling Test")
    print("=" * 60)

    print("Input Shape   :", dummy.shape)
    print("Output Shape  :", pooled.shape)
    print("Weights Shape :", weights.shape)

    print("=" * 60)

    # --------------------------------------------------------
    # Check Attention Sum
    # --------------------------------------------------------

    print("\nFirst Sample Attention Sum :")

    print(
        weights[0].sum().item()
    )

    # ========================================================
    # Parameter Count
    # ========================================================

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    print("\nTrainable Parameters :", trainable)
    print("Total Parameters     :", total)

    print("=" * 60)
