import torch
import torch.nn as nn
import torch.nn.functional as F

class RegistrationLoss(nn.Module):
    def __init__(
        self,
        lambda_global=1.0,
        lambda_local=0.5,
        lambda_bi=0.1,
        lambda_eqm=0.1,
        lambda_smooth=0.01
    ):
        super().__init__()
        self.lambda_global = lambda_global
        self.lambda_local = lambda_local
        self.lambda_bi = lambda_bi
        self.lambda_eqm = lambda_eqm
        self.lambda_smooth = lambda_smooth

    def smoothness(self, disp):
        dx = torch.abs(disp[:, :, :, 1:] - disp[:, :, :, :-1]).mean()
        dy = torch.abs(disp[:, :, 1:, :] - disp[:, :, :-1, :]).mean()
        return dx + dy

    def forward(self, outputs, target):
        coarse = outputs["coarse"]
        final = outputs["final"]
        delta_d = outputs["delta_d"]
        match = outputs["match"]

        loss_global = F.l1_loss(coarse, target)
        loss_local = F.l1_loss(final, target)
        loss_bi = match["bi_loss"]
        loss_eqm = match["eqm_loss"]
        loss_smooth = self.smoothness(delta_d)

        total = (
            self.lambda_global * loss_global
            + self.lambda_local * loss_local
            + self.lambda_bi * loss_bi
            + self.lambda_eqm * loss_eqm
            + self.lambda_smooth * loss_smooth
        )

        logs = {
            "loss_total": total.item(),
            "loss_global": loss_global.item(),
            "loss_local": loss_local.item(),
            "loss_bi": loss_bi.item(),
            "loss_eqm": loss_eqm.item(),
            "loss_smooth": loss_smooth.item(),
        }
        return total, logs