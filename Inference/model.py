import torch
from .UNet import UNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_model(state_path = "Inference/weights/base.pth", device=DEVICE):
    model = UNet(3, 3, 3).to(DEVICE)
    state = torch.load(str(state_path), map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
