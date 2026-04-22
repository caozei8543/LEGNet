import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import PairedRegistrationDataset
from models import LEGNet
from losses import RegistrationLoss
from utils.config import load_config
from utils.checkpoint import load_checkpoint

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--ckpt", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    test_ds = PairedRegistrationDataset(cfg["data"]["test_root"], cfg["data"]["img_size"], training=False)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    model = LEGNet(
        in_channels=cfg["model"]["in_channels"],
        base_channels=cfg["model"]["base_channels"],
        num_dirs=cfg["model"]["num_dirs"],
        num_scales=cfg["model"]["num_scales"]
    ).to(device)

    load_checkpoint(args.ckpt, model, map_location=device)
    model.eval()

    criterion = RegistrationLoss()

    total_loss = 0.0
    with torch.no_grad():
        for batch in tqdm(test_loader):
            source = batch["source"].float().to(device)
            target = batch["target"].float().to(device)
            outputs = model(source, target)
            loss, _ = criterion(outputs, target)
            total_loss += loss.item()

    print("Test loss:", total_loss / max(len(test_loader), 1))

if __name__ == "__main__":
    main()