from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
import numpy as np


class SegmentationDataset(Dataset):
    def __init__(self, image_dir, mask_dir, size=256):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        valid = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
        self.images = sorted(p for p in self.image_dir.iterdir()
                             if p.is_file() and p.suffix.lower() in valid)
        if not self.images:
            raise RuntimeError(f"No images found in {self.image_dir}")
        self.size = (size, size)
        missing = [p.name for p in self.images if not (self.mask_dir / (p.stem + ".png")).exists()]
        if missing:
            raise RuntimeError(f"Missing matching masks, e.g. {missing[:5]}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image_path = self.images[index]
        mask_path = self.mask_dir / (image_path.stem + ".png")
        image = Image.open(image_path).convert("RGB").resize(self.size, Image.Resampling.BILINEAR)
        mask = Image.open(mask_path).convert("L").resize(self.size, Image.Resampling.NEAREST)
        x = np.asarray(image, dtype=np.float32) / 255.0
        y = (np.asarray(mask, dtype=np.uint8) >= 128).astype(np.float32)
        x = torch.from_numpy(x).permute(2, 0, 1)
        y = torch.from_numpy(y).unsqueeze(0)
        return x, y
