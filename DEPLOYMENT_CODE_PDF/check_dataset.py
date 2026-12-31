from pathlib import Path

dataset = Path("dataset")

folders = [
    dataset / "train" / "images",
    dataset / "train" / "masks",
    dataset / "val" / "images",
    dataset / "val" / "masks"
]

print("\nGREEN AI - DATASET CHECK")
print("-" * 35)

for folder in folders:
    if folder.exists():
        images = list(folder.glob("*.png"))
        print(f"{folder}: {len(images)} PNG files")
    else:
        print(f"Folder not found: {folder}")

print("\nDataset check completed.")