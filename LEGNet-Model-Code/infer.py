import argparse
import cv2
import torch
import numpy as np

from models import LEGNet
from utils.config import load_config
from utils.checkpoint import load_checkpoint
from data.augment import resize_img, img_to_tensor
from utils.visualize import tensor_to_img

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--source", type=str, required=True)
    parser.add_argument("--target", type=str, required=True)
    parser.add_argument("--out", type=str, default="result.png")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    model = LEGNet(
        in_channels=cfg["model"]["in_channels"],
        base_channels=cfg["model"]["base_channels"],
        num_dirs=cfg["model"]["num_dirs"],
        num_scales=cfg["model"]["num_scales"]
    ).to(device)

    load_checkpoint(args.ckpt, model, map_location=device)
    model.eval()

    src = cv2.imread(args.source, cv2.IMREAD_COLOR)
    tgt = cv2.imread(args.target, cv2.IMREAD_COLOR)
    src = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
    tgt = cv2.cvtColor(tgt, cv2.COLOR_BGR2RGB)

    src = resize_img(src, cfg["data"]["img_size"])
    tgt = resize_img(tgt, cfg["data"]["img_size"])

    source = torch.from_numpy(img_to_tensor(src)).unsqueeze(0).float().to(device)
    target = torch.from_numpy(img_to_tensor(tgt)).unsqueeze(0).float().to(device)

    with torch.no_grad():
        outputs = model(source, target)
        final = outputs["final"][0]

    out_img = tensor_to_img(final)
    cv2.imwrite(args.out, cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR))
    print(f"Saved result to {args.out}")

if __name__ == "__main__":
    main()