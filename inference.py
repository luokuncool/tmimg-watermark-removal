import torch
from PIL import Image
from torchvision import transforms

from model import UNet

device = "cuda" if torch.cuda.is_available() else "cpu"

# 加载模型
model = UNet(in_channels=3, out_channels=3).to(device)
model.load_state_dict(torch.load("tmimg_watermark_model.bin", map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])

to_pil = transforms.ToPILImage()


def remove_watermark(image: Image.Image) -> Image.Image:
    """输入 PIL 图片，输出去水印后的 PIL 图片"""
    orig_size = image.size
    x = transform(image).unsqueeze(0).to(device)  # [1,3,H,W]
    with torch.no_grad():
        y = model(x)
        y = torch.clamp(y, 0, 1)
    return to_pil(y.squeeze(0).cpu()).resize(orig_size, Image.BICUBIC)
