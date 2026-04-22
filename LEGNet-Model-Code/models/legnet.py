import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbone import HierarchicalBackbone
from .ecbm import ECBM
from .glct import GLCT
from .warper import affine_warp, displacement_warp, normalize_flow

class LEGNet(nn.Module):
    def __init__(self, in_channels=3, base_channels=64, num_dirs=8, num_scales=3):
        super().__init__()
        self.backbone = HierarchicalBackbone(
            in_channels=in_channels,
            base_channels=base_channels,
            num_dirs=num_dirs,
            num_scales=num_scales
        )
        self.ecbm = ECBM(base_channels * 4)
        self.glct = GLCT(base_channels * 4)

    def forward(self, source, target):
        fs = self.backbone(source)
        ft = self.backbone(target)

        fs3 = fs[-1]
        ft3 = ft[-1]

        match = self.ecbm(fs3, ft3)

        theta_g, delta_d = self.glct(fs3, ft3)

        coarse, _ = affine_warp(source, theta_g)

        # local residual in pixel-like scale -> normalize for grid_sample
        delta_d_up = F.interpolate(delta_d, size=source.shape[-2:], mode="bilinear", align_corners=False)
        delta_d_norm = normalize_flow(delta_d_up, source.shape[-2], source.shape[-1])

        final, _ = displacement_warp(coarse, delta_d_norm)

        return {
            "theta_g": theta_g,
            "delta_d": delta_d_up,
            "coarse": coarse,
            "final": final,
            "match": match
        }