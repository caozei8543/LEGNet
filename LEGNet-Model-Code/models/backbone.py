import torch
import torch.nn as nn
from .lgea import LGEA

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)

class HierarchicalBackbone(nn.Module):
    def __init__(self, in_channels=3, base_channels=64, num_dirs=8, num_scales=3):
        super().__init__()
        self.stage1 = ConvBlock(in_channels, base_channels)
        self.stage2 = ConvBlock(base_channels, base_channels * 2)
        self.stage3 = ConvBlock(base_channels * 2, base_channels * 4)

        self.pool = nn.MaxPool2d(2, 2)

        self.lgea1 = LGEA(base_channels, num_dirs=num_dirs, num_scales=num_scales)
        self.lgea2 = LGEA(base_channels * 2, num_dirs=num_dirs, num_scales=num_scales)
        self.lgea3 = LGEA(base_channels * 4, num_dirs=num_dirs, num_scales=num_scales)

    def forward(self, x):
        f1 = self.stage1(x)
        f1 = self.lgea1(f1)

        x2 = self.pool(f1)
        f2 = self.stage2(x2)
        f2 = self.lgea2(f2)

        x3 = self.pool(f2)
        f3 = self.stage3(x3)
        f3 = self.lgea3(f3)

        return [f1, f2, f3]