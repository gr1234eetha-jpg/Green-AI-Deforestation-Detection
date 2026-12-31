from pathlib import Path
import torch
from torch.utils.data import DataLoader
from data.dataset import SegmentationDataset
from models.unet_model import UNet

def main():
    ds=SegmentationDataset("dataset/test/images","dataset/test/masks",256)
    loader=DataLoader(ds,batch_size=4,shuffle=False,num_workers=0)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck=torch.load("checkpoints/best_unet.pth",map_location=device)
    model=UNet().to(device); model.load_state_dict(ck["model_state_dict"]); model.eval()
    inter=union=0.0
    with torch.no_grad():
        for x,y in loader:
            p=(torch.sigmoid(model(x.to(device)))>=0.5).float()
            y=y.to(device); inter+=(p*y).sum().item(); union+=(p+y).sum().item()
    dice=(2*inter+1e-7)/(union+1e-7)
    print(f"TEST SET ({len(ds)} tiles) | Dice score: {dice:.4f}")
if __name__=="__main__": main()
