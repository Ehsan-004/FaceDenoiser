from torchvision import transforms
from PIL import Image
import torch
from torchvision.transforms.functional import to_pil_image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def denoise(
    image,
    model,
    device = DEVICE,
    save_path="result.png"
):
    model.eval()

    to_tensor = transforms.ToTensor()

    img_tensor = to_tensor(image).unsqueeze(0).to(device)  # [1, C, H, W]

    with torch.no_grad():
        output = model(img_tensor)

    out_img = output[0].cpu().clamp(0, 1)
    to_pil_image(out_img).save(save_path)
    return out_img
