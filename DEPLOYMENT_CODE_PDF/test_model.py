import torch
from models.unet_model import UNet

def main():
    model = UNet()
    x = torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        y = model(x)
    assert tuple(y.shape) == (1, 1, 256, 256), tuple(y.shape)
    print("PASS: U-Net forward test")
    print("Input shape :", tuple(x.shape))
    print("Output shape:", tuple(y.shape))
    print("Device      :", "CUDA available" if torch.cuda.is_available() else "CPU")

if __name__ == "__main__":
    main()
