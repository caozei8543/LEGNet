import torch
import torch.nn as nn
import torch.nn.functional as F

class ECBM(nn.Module):
    """
    Equivariance-Consistency-Guided Bidirectional Matching
    """
    def __init__(self, channels, tau=0.07):
        super().__init__()
        self.tau = tau
        self.conf_pred = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 1, 1),
            nn.Sigmoid()
        )

    def _corr(self, fs, ft):
        """
        fs: [B,C,H,W]
        ft: [B,C,H,W]
        return: [B,HW,HW]
        """
        b, c, h, w = fs.shape
        fsf = fs.flatten(2).transpose(1, 2)  # [B,HW,C]
        ftf = ft.flatten(2)                  # [B,C,HW]
        corr = torch.bmm(fsf, ftf) / (c ** 0.5)
        corr = corr / self.tau
        return torch.softmax(corr, dim=-1)

    def _simulated_perturb(self, x):
        # lightweight equivariance test: flip + small blur-like pooling
        x1 = torch.flip(x, dims=[-1])
        x2 = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        return 0.5 * x1 + 0.5 * x2

    def forward(self, fs, ft):
        corr_st = self._corr(fs, ft)
        corr_ts = self._corr(ft, fs)

        fs_p = self._simulated_perturb(fs)
        ft_p = self._simulated_perturb(ft)
        corr_st_p = self._corr(fs_p, ft_p)
        corr_ts_p = self._corr(ft_p, fs_p)

        eqm_loss = F.mse_loss(corr_st, corr_st_p) + F.mse_loss(corr_ts, corr_ts_p)
        bi_loss = F.mse_loss(corr_st, corr_ts.transpose(1, 2))

        conf = self.conf_pred(torch.cat([fs, ft], dim=1))

        corr_st = corr_st * conf.flatten(1, 2).mean(dim=-1, keepdim=True)
        corr_ts = corr_ts * conf.flatten(1, 2).mean(dim=-1, keepdim=True)

        return {
            "corr_st": corr_st,
            "corr_ts": corr_ts,
            "eqm_loss": eqm_loss,
            "bi_loss": bi_loss,
            "confidence": conf
        }