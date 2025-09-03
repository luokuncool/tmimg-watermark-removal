import os

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from model import UNet


class WatermarkDataset(Dataset):
    def __init__(self, watermark_dir, clean_dir, transform=None):
        """
        watermark_dir: 带水印图像目录
        clean_dir: 原始图像目录
        transform: 图像预处理（如 Resize, ToTensor 等）
        """
        self.watermark_dir = watermark_dir
        self.clean_dir = clean_dir
        self.transform = transform
        # 假设带水印图与原图文件名相同
        self.file_names = sorted(os.listdir(watermark_dir))

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, idx):
        fname = self.file_names[idx]
        # 加载带水印图像和原图
        water_path = os.path.join(self.watermark_dir, fname)
        clean_path = os.path.join(self.clean_dir, fname)
        water_img = Image.open(water_path).convert('RGB')
        clean_img = Image.open(clean_path).convert('RGB')
        # 应用相同的预处理
        if self.transform:
            water_img = self.transform(water_img)
            clean_img = self.transform(clean_img)
        return water_img, clean_img


# ----------------- 超参数和设置 -----------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# 数据路径，根据实际情况修改
train_water_dir = 'dataset/train/watermark'
train_clean_dir = 'dataset/train/clean'
val_water_dir = 'dataset/val/watermark'
val_clean_dir = 'dataset/val/clean'

num_epochs = 50
batch_size = 64
learning_rate = 1e-4
# 感知损失权重
perceptual_weight = 0.05

# ----------------- 数据加载 -----------------
# 预处理：调整大小并转换为Tensor
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])
train_dataset = WatermarkDataset(train_water_dir, train_clean_dir, transform)
val_dataset = WatermarkDataset(val_water_dir, val_clean_dir, transform)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

# ----------------- 模型、损失函数与优化器 -----------------
model = UNet(in_channels=3, out_channels=3).to(device)
model_path = "best_model.bin"  # 训练时保存的模型权重
if os.path.isfile(model_path):
    model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()
# L1 损失函数
criterion_L1 = nn.L1Loss()
# 感知损失：使用预训练 VGG 网络提取特征
vgg = models.vgg19(pretrained=True).features[:28].to(device).eval()
for param in vgg.parameters():
    param.requires_grad = False
criterion_MSE = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# ----------------- 混合精度 -----------------
scaler = GradScaler()

best_val_loss = float('inf')
global_step = 0

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])


# ----------------- 训练循环 -----------------
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for batch_idx, (watermarks, cleans) in enumerate(train_loader):
        watermarks = watermarks.to(device)
        cleans = cleans.to(device)
        optimizer.zero_grad()

        # 前向传播 + 反向传播（混合精度）
        with autocast():
            outputs = model(watermarks)
            loss_l1 = criterion_L1(outputs, cleans)
            # 计算感知损失：先对输出和目标进行VGG所需的归一化
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)
            outputs_norm = (outputs - mean) / std
            cleans_norm = (cleans - mean) / std
            features_out = vgg(outputs_norm)
            features_clean = vgg(cleans_norm)
            loss_vgg = criterion_MSE(features_out, features_clean)
            # 总损失
            loss = loss_l1 + perceptual_weight * loss_vgg

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        global_step += 1
    # ----------------- 验证集评估 -----------------
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for watermarks, cleans in val_loader:
            watermarks = watermarks.to(device)
            cleans = cleans.to(device)
            outputs = model(watermarks)
            loss_val = criterion_L1(outputs, cleans)
            val_loss += loss_val.item() * watermarks.size(0)
    # 计算平均验证损失（每像素L1误差）
    val_loss = val_loss / len(val_dataset)
    print(f"Epoch [{epoch + 1}/{num_epochs}] 训练损失: {running_loss / len(train_loader):.4f}  验证损失: {val_loss:.4f}")

    # ----------------- 模型保存 -----------------
    # 保存验证损失最好的模型
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), 'best_model.bin')
