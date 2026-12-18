"""
Frozen backbone only. Returns raw backbone features [B, T, D_backbone].

Change: the 1280 -> 128 projection has moved into model.py so that it is
TRAINED. Before, it sat here with random weights, ran under no_grad and was
never saved, so the deployed app depended on the random seed reproducing it.
"""

import torch
import torch.nn as nn
import timm

# timm names. "efficientvit_b0" is the MIT EfficientViT
# (Cai et al., ICCV 2023), NOT the MSRA EfficientViT (Liu et al., CVPR 2023).
SUPPORTED_BACKBONES = ["efficientvit_b0", "resnet18"]


class BackboneExtractor(nn.Module):

    def __init__(self, backbone="efficientvit_b0", pretrained=True):

        super().__init__()

        self.backbone_name = backbone

        self.backbone = timm.create_model(
            backbone,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg"
        )

        for p in self.backbone.parameters():
            p.requires_grad = False

        self.backbone.eval()

        with torch.no_grad():
            self.out_dim = self.backbone(torch.randn(1, 3, 224, 224)).shape[1]

    def train(self, mode=True):
        # Keep the frozen backbone in eval mode (BatchNorm statistics fixed)
        super().train(False)
        return self

    @torch.no_grad()
    def forward(self, frames):
        """frames: [B, T, 3, 224, 224] -> features: [B, T, out_dim]"""
        B, T, C, H, W = frames.shape
        feats = self.backbone(frames.reshape(B * T, C, H, W))
        return feats.reshape(B, T, -1)

    def num_params(self):
        return sum(p.numel() for p in self.backbone.parameters())


if __name__ == "__main__":

    from config import PRETRAINED

    for name in SUPPORTED_BACKBONES:
        m = BackboneExtractor(name, PRETRAINED)
        print(f"{name:16s} output dim {m.out_dim:5d}   params {m.num_params():,}")
