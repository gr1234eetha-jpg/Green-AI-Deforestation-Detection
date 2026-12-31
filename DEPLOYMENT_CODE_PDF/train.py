import argparse
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from data.dataset import SegmentationDataset
from models.unet_model import UNet


def dice_score(logits, targets, eps=1e-7):
    preds = (torch.sigmoid(logits) >= 0.5).float()
    intersection = (preds * targets).sum(dim=(1, 2, 3))
    union = preds.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    return ((2 * intersection + eps) / (union + eps)).mean().item()


def main():
    parser = argparse.ArgumentParser(description="Train U-Net on labelled deforestation masks")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ds = SegmentationDataset("dataset/train/images", "dataset/train/masks", args.size)
    val_ds = SegmentationDataset("dataset/val/images", "dataset/val/masks", args.size)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()
    Path("checkpoints").mkdir(exist_ok=True)

    print(f"Device: {device} | Training tiles: {len(train_ds)} | Validation tiles: {len(val_ds)}")
    best_dice = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss, val_dice = 0.0, 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                logits = model(images)
                val_loss += criterion(logits, masks).item()
                val_dice += dice_score(logits, masks)

        train_loss /= max(1, len(train_loader))
        val_loss /= max(1, len(val_loader))
        val_dice /= max(1, len(val_loader))
        print(f"Epoch {epoch}/{args.epochs} | train loss {train_loss:.4f} "
              f"| val loss {val_loss:.4f} | val Dice {val_dice:.4f}")
        if val_dice > best_dice:
            best_dice = val_dice
            torch.save({"model_state_dict": model.state_dict(),
                        "image_size": args.size,
                        "best_val_dice": best_dice}, "checkpoints/best_unet.pth")
    print("Training complete. Best checkpoint: checkpoints/best_unet.pth")


if __name__ == "__main__":
    main()
