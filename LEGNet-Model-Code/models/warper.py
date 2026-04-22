import torch
import torch.nn.functional as F

def affine_warp(image, theta):
    """
    image: [B,C,H,W]
    theta: [B,2,3]
    """
    b, c, h, w = image.shape
    grid = F.affine_grid(theta, size=image.size(), align_corners=False)
    warped = F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return warped, grid

def displacement_warp(image, disp):
    """
    disp: [B,2,H,W], normalized grid displacement in [-1,1]
    """
    b, c, h, w = image.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, h, device=image.device),
        torch.linspace(-1, 1, w, device=image.device),
        indexing="ij"
    )
    base_grid = torch.stack([xx, yy], dim=-1).unsqueeze(0).repeat(b, 1, 1, 1)
    grid = base_grid + disp.permute(0, 2, 3, 1)
    warped = F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return warped, grid

def normalize_flow(flow, h, w):
    """
    Convert pixel flow to normalized [-1,1] flow.
    flow: [B,2,H,W] in pixels
    """
    flow_norm = torch.zeros_like(flow)
    flow_norm[:, 0] = flow[:, 0] * 2.0 / max(w - 1, 1)
    flow_norm[:, 1] = flow[:, 1] * 2.0 / max(h - 1, 1)
    return flow_norm