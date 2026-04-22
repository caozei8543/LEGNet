import torch
import torch.nn as nn
import torch.nn.functional as F

class DirectionalBranch(nn.Module):
    def __init__(self, channels, num_dirs=8):
        super().__init__()
        self.num_dirs = num_dirs
        self.convs = nn.ModuleList([
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
            for _ in range(num_dirs)
        ])
        self.weights = nn.Parameter(torch.ones(num_dirs) / num_dirs)

    def forward(self, x):
        outs = []
        for conv in self.convs:
            outs.append(conv(x))
        w = torch.softmax(self.weights, dim=0)
        out = 0
        for i in range(self.num_dirs):
            out = out + w[i] * outs[i]
        return out

class MultiScaleBranch(nn.Module):
    def __init__(self, channels, num_scales=3):
        super().__init__()
        self.convs = nn.ModuleList()
        for i in range(num_scales):
            k = 3 + 2 * i
            p = k // 2
            self.convs.append(nn.Conv2d(channels, channels, kernel_size=k, padding=p, bias=False))

    def forward(self, x):
        feats = [conv(x) for conv in self.convs]
        out = sum(feats) / len(feats)
        return out

class LGEA(nn.Module):
    """
    Learnable Geometric Equivariant Attention
    """
    def __init__(self, channels, num_dirs=8, num_scales=3):
        super().__init__()
        self.dir_branch = DirectionalBranch(channels, num_dirs=num_dirs)
        self.scale_branch = MultiScaleBranch(channels, num_scales=num_scales)

        self.enc = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

        self.q_proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.k_proj = nn.Conv2d(channels, channels, 1, bias=False)
        self.v_proj = nn.Conv2d(channels, channels, 1, bias=False)

        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels)
        )

        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        geo_dir = self.dir_branch(x)
        geo_scale = self.scale_branch(x)
        geo = self.enc(torch.cat([geo_dir, geo_scale], dim=1))

        q = self.q_proj(x)
        k = self.k_proj(geo)
        v = self.v_proj(geo)

        b, c, h, w = q.shape
        qf = q.flatten(2).transpose(1, 2)  # [B,HW,C]
        kf = k.flatten(2)                  # [B,C,HW]
        vf = v.flatten(2).transpose(1, 2)  # [B,HW,C]

        attn = torch.bmm(qf, kf) / (c ** 0.5)
        attn = torch.softmax(attn, dim=-1)
        out = torch.bmm(attn, vf)
        out = out.transpose(1, 2).reshape(b, c, h, w)
        out = self.out_proj(out)

        g = self.gate(torch.cat([x, out], dim=1))
        return g * out + (1.0 - g) * x