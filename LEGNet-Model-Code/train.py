import os
import argparse
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import PairedRegistrationDataset
from models import LEGNet
from losses import RegistrationLoss
from utils.config import load_config
from utils.checkpoint import save_checkpoint

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])

    device = torch.device(cfg["device"] if torch.cuda.is_available() else "cpu")

    train_ds = PairedRegistrationDataset(cfg["data"]["train_root"], cfg["data"]["img_size"], training=True)
    val_ds = PairedRegistrationDataset(cfg["data"]["val_root"], cfg["data"]["img_size"], training=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["data"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=1
    )

    model = LEGNet(
        in_channels=cfg["model"]["in_channels"],
        base_channels=cfg["model"]["base_channels"],
        num_dirs=cfg["model"]["num_dirs"],
        num_scales=cfg["model"]["num_scales"]
    ).to(device)

    criterion = RegistrationLoss(
        lambda_global=cfg["loss"]["lambda_global"],
        lambda_local=cfg["loss"]["lambda_local"],
        lambda_bi=cfg["loss"]["lambda_bi"],
        lambda_eqm=cfg["loss"]["lambda_eqm"],
        lambda_smooth=cfg["loss"]["lambda_smooth"]
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"]
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["train"]["epochs"],
        eta_min=cfg["train"]["min_lr"]
    )

    os.makedirs(cfg["train"]["save_dir"], exist_ok=True)
    best_val = float("inf")
    patience = 0

    for epoch in range(cfg["train"]["epochs"]):
        model.train()
        train_loss = 0.0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg['train']['epochs']}"):
            source = batch["source"].float().to(device)
            target = batch["target"].float().to(device)

            outputs = model(source, target)
            loss, logs = criterion(outputs, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        scheduler.step()
        train_loss /= max(len(train_loader), 1)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                source = batch["source"].float().to(device)
                target = batch["target"].float().to(device)
                outputs = model(source, target)
                loss, _ = criterion(outputs, target)
                val_loss += loss.item()

        val_loss /= max(len(val_loader), 1)
        print(f"[Epoch {epoch+1}] train_loss={train_loss:.4f} val_loss={val_loss:.4f}")

        save_checkpoint(os.path.join(cfg["train"]["save_dir"], "last.pth"), model, optimizer, epoch, best_val)

        if val_loss < best_val:
            best_val = val_loss
            patience = 0
            save_checkpoint(os.path.join(cfg["train"]["save_dir"], "best.pth"), model, optimizer, epoch, best_val)
        else:
            patience += 1

        if patience >= cfg["train"]["early_stop_patience"]:
            print("Early stopping triggered.")
            break

if __name__ == "__main__":
    main()