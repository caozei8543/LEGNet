import torch
import torch.nn as nn
import torch.nn.functional as F

class GlobalAffineHead(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_ch, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 6)
        )

    def forward(self, x):
        theta = self.net(x).view(-1, 2, 3)
        identity = torch.tensor([[1, 0, 0], [0, 1, 0]], dtype=x.dtype, device=x.device)
        identity = identity.unsqueeze(0).repeat(x.shape[0], 1, 1)
        theta = theta * 0.1 + identity
        return theta

class LocalResidualHead(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 2, 3, padding=1)
        )

    def forward(self, x):
        return self.net(x)

class GLCT(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.global_head = GlobalAffineHead(in_ch)
        self.local_head = LocalResidualHead(in_ch)
        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch * 2, in_ch, 1, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, fs, ft):
        feat = self.fuse(torch.cat([fs, ft], dim=1))
        theta_g = self.global_head(feat)
        delta_d = self.local_head(feat)
        return theta_g, delta_d