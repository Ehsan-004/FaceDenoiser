import torch
import torch.nn as nn
from piq import ssim
from models.UNet import UNet
# from pytorch_msssim import ms_ssim

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_model(d=2):
    model = UNet(3, 3, d).to(DEVICE)
    return model


class FaceUNetLoss(nn.Module):
    def __init__(self, lambda_ssim: float = 0.3):
        super().__init__()
        self.lambda_ssim = lambda_ssim
        self.mse_loss = nn.MSELoss()
        
    def forward(self, pred, target):

        mse_part = self.mse_loss(pred, target)
        ssim_part = 1 - ssim(pred, target)
        return mse_part + self.lambda_ssim * ssim_part

