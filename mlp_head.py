import torch
import torch.nn as nn

from config import (
    EMBED_DIM,
    DROPOUT
)


class ResidualMLPHead(nn.Module):

    def __init__(self, num_classes, dropout=DROPOUT):

        super().__init__()

        # ====================================================
        # Residual Projection Block
        # ====================================================

        self.block = nn.Sequential(

            nn.Linear(
                EMBED_DIM,
                256
            ),

            nn.LayerNorm(256),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(
                256,
                EMBED_DIM
            )
        )

        # ====================================================
        # Normalization + Classification
        # ====================================================

        self.norm = nn.LayerNorm(
            EMBED_DIM
        )

        self.dropout = nn.Dropout(
            dropout
        )

        self.classifier = nn.Linear(
            EMBED_DIM,
            num_classes
        )

    # ========================================================

    def forward(self, x):

        """
        Input:
            x : [B, 128]

        Output:
            logits : [B, num_classes]
        """

        # ----------------------------------------------------
        # Residual
        # ----------------------------------------------------

        residual = x

        # ----------------------------------------------------
        # Projection Block
        # ----------------------------------------------------

        x = self.block(x)

        # ----------------------------------------------------
        # Residual Connection
        # ----------------------------------------------------

        x = x + residual

        # ----------------------------------------------------
        # Normalization
        # ----------------------------------------------------

        x = self.norm(x)

        x = self.dropout(x)

        # ----------------------------------------------------
        # Classification
        # ----------------------------------------------------

        logits = self.classifier(x)

        return logits


# ============================================================
# TESTING
# ============================================================

if __name__ == "__main__":

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model = ResidualMLPHead(num_classes=97).to(device)

    model.eval()

    # --------------------------------------------------------
    # Dummy Input
    # --------------------------------------------------------

    dummy = torch.randn(
        4,
        EMBED_DIM
    ).to(device)

    # --------------------------------------------------------
    # Forward Pass
    # --------------------------------------------------------

    with torch.no_grad():

        output = model(dummy)

    # ========================================================
    # Results
    # ========================================================

    print("\n" + "=" * 60)
    print("MLP Head Test")
    print("=" * 60)

    print("Input Shape  :", dummy.shape)
    print("Output Shape :", output.shape)

    print("Expected     :", (4, 97))

    print("=" * 60)

    # --------------------------------------------------------
    # Parameters
    # --------------------------------------------------------

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    total = sum(
        p.numel()
        for p in model.parameters()
    )

    print(
        f"Trainable Parameters : {trainable:,}"
    )

    print(
        f"Total Parameters     : {total:,}"
    )

    print("=" * 60)
