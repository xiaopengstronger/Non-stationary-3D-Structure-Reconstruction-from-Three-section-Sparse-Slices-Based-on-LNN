# ===================== 训练配置参数（用户仅需修改这部分）=====================
import os
import torch
import h5py
import numpy as np
import yaml
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
from torchmetrics.image import StructuralSimilarityIndexMeasure
from torch.cuda.amp import autocast, GradScaler
from torch.optim.lr_scheduler import CosineAnnealingLR

# -------------------------- 路径配置 --------------------------
TRAIN_VOXEL_PATH = "./data/train_voxel/"  # 训练体素文件夹（.h5格式）
VAL_VOXEL_PATH = "./data/val_voxel/"      # 验证体素文件夹（.h5格式）
CKPT_SAVE_DIR = "./ckpt/"                 # 模型保存目录（自动创建）
LOG_SAVE_DIR = "./logs/"                  # 训练日志目录（自动创建）
# -------------------------- 采样配置（与推理一致） --------------------------
SAMPLE_Z =  [15, 31, 47, 63, 79, 95, 111, 127]  # XY面稀疏采样Z坐标
SAMPLE_Y =  [15, 31, 47, 63, 79, 95, 111, 127]  # XZ面稀疏采样Y坐标
# -------------------------- 训练超参 --------------------------
EPOCHS = 300               # 训练轮数
BATCH_SIZE = 1             # 批次大小（16G单卡=1，32G=2）
LR = 1e-4                  # 初始学习率
WEIGHT_DECAY = 1e-5        # 权重衰减（抗过拟合）
SAVE_INTERVAL = 5          # 每N轮验证一次并保存
MIXED_PRECISION = True     # 混合精度训练（必开，省显存）
# -------------------------- 模型参数 --------------------------
FEAT_DIM = 32              # 基础特征通道数
FUSION_FEAT_DIM = 64       # 融合特征通道数
# -------------------------- 设备配置 --------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# LNN专用参数（数值稳定性保障）
EPS = 1e-6                 # 避免log(0)的极小值

# ===================== 自动创建目录 =====================
os.makedirs(CKPT_SAVE_DIR, exist_ok=True)
os.makedirs(LOG_SAVE_DIR, exist_ok=True)

# ===================== 1. 数据集定义（与原代码完全一致）=====================
# 三维体素数据增强（刚性变换，保结构）
class VoxelTransform:
    def __call__(self, voxel):
        # 随机翻转（Z/Y/X轴）
        if torch.rand(1) > 0.5:
            voxel = voxel.flip(1)
        if torch.rand(1) > 0.5:
            voxel = voxel.flip(2)
        if torch.rand(1) > 0.5:
            voxel = voxel.flip(3)
        # 随机旋转90°倍数（绕Z轴）
        rot_k = torch.randint(0, 4, (1,)).item()
        voxel = torch.rot90(voxel, k=rot_k, dims=[2, 3])
        return voxel

# 三维体素数据集类
class Voxel2SliceDataset(Dataset):
    def __init__(self, voxel_dir, sample_z, sample_y, transform=None):
        self.voxel_paths = [os.path.join(voxel_dir, f) for f in os.listdir(voxel_dir) if f.endswith('.h5')]
        assert len(self.voxel_paths) > 0, f"体素文件夹{voxel_dir}无.h5文件"
        self.sample_z = sample_z
        self.sample_y = sample_y
        self.transform = transform

    def load_voxel(self, path):
        # 加载.h5体素 → [1,128,128,128]，归一化0~1
        with h5py.File(path, 'r') as f:
            voxel = f['voxel'][:]
        assert voxel.shape == (128,128,128), f"体素{path}尺寸错误，需128×128×128"
        voxel = torch.from_numpy(voxel).float()
        if voxel.max() > 1.0:
            voxel = voxel / 255.0
        return voxel.unsqueeze(0)

    def __getitem__(self, idx):
        voxel = self.load_voxel(self.voxel_paths[idx])
        if self.transform is not None:
            voxel = self.transform(voxel)
        # 生成输入：XY/XZ各8张稀疏切片 [8,1,128,128]
        xy_sparse = torch.stack([voxel[0, z, :, :] for z in self.sample_z], dim=0).unsqueeze(1)
        xz_sparse = torch.stack([voxel[0, :, y, :] for y in self.sample_y], dim=0).unsqueeze(1)
        # 生成标签：128张完整XY切片 [128,1,128,128]
        label = voxel.squeeze(0).unsqueeze(1)
        return {'xy_sparse': xy_sparse, 'xz_sparse': xz_sparse}, label

    def __len__(self):
        return len(self.voxel_paths)

# 初始化数据加载器
def init_dataloader():
    train_dataset = Voxel2SliceDataset(TRAIN_VOXEL_PATH, SAMPLE_Z, SAMPLE_Y, VoxelTransform())
    val_dataset = Voxel2SliceDataset(VAL_VOXEL_PATH, SAMPLE_Z, SAMPLE_Y, None)
    train_dl = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_dl = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    return train_dl, val_dl

# ===================== 2. LNN核心层定义（新增）=====================
# LNN 2D卷积层（对数域运算）
class LnConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.eps = EPS

    def forward(self, x):
        # 步骤：保证输入非负 → 对数变换 → 卷积 → 指数还原
        x = torch.clamp(x, min=self.eps)  # 避免log(0)
        x_log = torch.log(x)
        out_log = self.conv(x_log)
        out = torch.exp(out_log)
        return out

# LNN 3D卷积层（对数域运算）
class LnConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.eps = EPS

    def forward(self, x):
        x = torch.clamp(x, min=self.eps)
        x_log = torch.log(x)
        out_log = self.conv(x_log)
        out = torch.exp(out_log)
        return out

# LNN 3D反卷积层（对数域运算，适配3D UNet上采样）
class LnConvTranspose3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0, bias=True):
        super().__init__()
        self.deconv = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride, padding, output_padding, bias=bias)
        self.eps = EPS

    def forward(self, x):
        x = torch.clamp(x, min=self.eps)
        x_log = torch.log(x)
        out_log = self.deconv(x_log)
        out = torch.exp(out_log)
        return out

# LNN 2D批归一化（适配对数域特征分布）
class LnBatchNorm2d(nn.BatchNorm2d):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__(num_features, eps, momentum, affine, track_running_stats)
        self.eps = EPS

    def forward(self, x):
        x = torch.clamp(x, min=self.eps)
        return super().forward(torch.log(x)).exp()

# LNN 3D批归一化（适配对数域特征分布）
class LnBatchNorm3d(nn.BatchNorm3d):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__(num_features, eps, momentum, affine, track_running_stats)
        self.eps = EPS

    def forward(self, x):
        x = torch.clamp(x, min=self.eps)
        return super().forward(torch.log(x)).exp()

# ===================== 3. 改进版基底网络（LNN替换原卷积）=====================
# LNN版轻量2D卷积（替换原Light2dConv，稀疏切片特征提取）
class LnLight2dConv(nn.Module):
    def __init__(self, in_c=1, out_c=32):
        super().__init__()
        # LNN替换：Conv2d→LnConv2d，BatchNorm2d→LnBatchNorm2d，ReLU→Softplus（保证非负）
        self.conv = nn.Sequential(
            LnConv2d(in_c, out_c, 3, 1, 1),
            LnBatchNorm2d(out_c),
            nn.Softplus(beta=1, threshold=20)  # 替代ReLU，输出非负适配LNN
        )
    def forward(self, x): return self.conv(x)

# LNN版轻量化3D UNet（替换原Light3dUNet，深层特征提取，核心基底改进）
class LnLight3dUNet(nn.Module):
    def __init__(self, in_c=64, out_c=64):
        super().__init__()
        # 下采样1：LNN 3D卷积+批归一化+Softplus
        self.down1 = nn.Sequential(
            LnConv3d(in_c, out_c, 3, 1, 1),
            LnBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20),
            LnConv3d(out_c, out_c, 3, 1, 1),
            LnBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20)
        )
        # 下采样2：步幅2下采样+LNN运算
        self.down2 = nn.Sequential(
            LnConv3d(out_c, out_c, 3, 2, 1),
            LnBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20),
            LnConv3d(out_c, out_c, 3, 1, 1),
            LnBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20)
        )
        # 上采样2：LNN 3D反卷积+批归一化+Softplus
        self.up2 = nn.Sequential(
            LnConvTranspose3d(out_c, out_c, 2, 2),  # 步幅2上采样，无padding
            LnBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20)
        )
        # 上采样1：LNN 3D卷积融合+批归一化+Softplus
        self.up1 = nn.Sequential(
            LnConv3d(out_c*2, out_c, 3, 1, 1),
            LnBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20)
        )
    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        u2 = self.up2(d2)
        u1 = self.up1(torch.cat([d1, u2], dim=1))
        return u1

# ===================== 4. 原有模块（无改动）=====================
# 3D注意力模块（通道+Z方向空间）
class Attention3d(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.ca = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Conv3d(c, c, 1), nn.Sigmoid())
        self.sa_z = nn.Sequential(nn.Conv3d(c, 1, 3, 1, 1), nn.Sigmoid())
    def forward(self, x):
        return self.ca(x) * x * self.sa_z(x)

# ===================== 5. 端到端核心模型（仅替换基底网络，其余无改动）=====================
class Sparse2FullSlice(nn.Module):
    def __init__(self, feat_dim=32, fusion_feat_dim=64, sample_z=[31,63,95,127], sample_y=[31,63,95,127]):
        super().__init__()
        self.sample_z = torch.tensor(sample_z).long().to(DEVICE)
        self.sample_y = torch.tensor(sample_y).long().to(DEVICE)
        # 核心替换：Light2dConv → LnLight2dConv（LNN版2D特征提取）
        self.conv2d_xy = LnLight2dConv(1, feat_dim)
        self.conv2d_xz = LnLight2dConv(1, feat_dim)
        # 坐标嵌入（无改动）
        self.emb_z = nn.Embedding(128, feat_dim).to(DEVICE)
        self.emb_y = nn.Embedding(128, feat_dim).to(DEVICE)
        # 3D平滑（无改动，分组卷积保特征）
        self.conv3d_smooth = nn.Conv3d(feat_dim, feat_dim, 3, 1, 1, groups=feat_dim)
        # Z方向门控（无改动）
        self.gate_z = nn.Sequential(nn.AdaptiveAvgPool3d((1,128,128)), nn.Conv3d(fusion_feat_dim, fusion_feat_dim, 1), nn.Sigmoid())
        # 核心替换：Light3dUNet → LnLight3dUNet（LNN版3D深层特征提取，基底网络改进）
        self.light3dunet = LnLight3dUNet(fusion_feat_dim, fusion_feat_dim)
        # 注意力+融合（无改动）
        self.attention = Attention3d(feat_dim)
        self.conv3d_fuse = nn.Conv3d(feat_dim, fusion_feat_dim, 1)
        # 3D→2D补全（无改动）
        self.conv3d_compress = nn.Conv3d(fusion_feat_dim, 1, 1)
        self.conv2d_final = nn.Sequential(nn.Conv2d(1,16,3,1,1), nn.ReLU(inplace=True), nn.Conv2d(16,1,3,1,1), nn.Sigmoid())

    def forward(self, xy_sparse, xz_sparse):
        B = xy_sparse.shape[0]
        # Step1: LNN版2D特征提取（原逻辑不变，4→8已适配）
        f_xy = self.conv2d_xy(xy_sparse.flatten(0,1)).unflatten(0, (B,8))
        f_xz = self.conv2d_xz(xz_sparse.flatten(0,1)).unflatten(0, (B,8))
        # Step2-6：所有特征融合、上采样、注意力逻辑完全无改动
        emb_z = self.emb_z(self.sample_z).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
        emb_y = self.emb_y(self.sample_y).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
        f_xy, f_xz = f_xy + emb_z, f_xz + emb_y
        f_xy = F.interpolate(f_xy.permute(0,2,1,3,4), (128,128,128), mode='trilinear', align_corners=False)
        f_xz = F.interpolate(f_xz.permute(0,2,1,3,4), (128,128,128), mode='trilinear', align_corners=False)
        f_xy, f_xz = self.conv3d_smooth(f_xy), self.conv3d_smooth(f_xz)
        f_concat = torch.cat([f_xy, f_xz], dim=1)
        f_fusion_shallow = f_concat * self.gate_z(f_concat)
        base_deep = self.light3dunet(f_fusion_shallow)
        f_ortho = self.attention(f_xy) + self.attention(f_xz)
        f_fusion_deep = base_deep + self.conv3d_fuse(f_ortho)
        f_compress = self.conv3d_compress(f_fusion_deep).squeeze(1)
        output = [self.conv2d_final(f_compress[:,z:z+1,:,:]) for z in range(128)]
        return torch.stack(output, dim=1)

# 初始化LNN改进版模型
model = Sparse2FullSlice(FEAT_DIM, FUSION_FEAT_DIM, SAMPLE_Z, SAMPLE_Y).to(DEVICE)

# ===================== 6. 损失函数、优化器、训练逻辑（与原代码完全一致，无任何改动）=====================
# Z方向连续性损失
def z_conti_loss(output):
    loss = 0.0
    for z in range(127):
        loss += nn.MSELoss()(output[:,z,:,:,:], output[:,z+1,:,:,:])
    return loss / 127

# 组合总损失
def total_loss(output, label):
    mse = nn.MSELoss()(output, label)
    ssim = 1 - StructuralSimilarityIndexMeasure(data_range=1.0).to(DEVICE)(output.flatten(0,1), label.flatten(0,1))
    z_conti = z_conti_loss(output)
    total = mse + 0.3 * ssim + 0.2 * z_conti
    loss_dict = {'mse':mse.item(), 'ssim':1-ssim.item(), 'z_conti':z_conti.item(), 'total':total.item()}
    return total, loss_dict

# 优化器与调度器
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
lr_scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
scaler = GradScaler() if MIXED_PRECISION and DEVICE.type == 'cuda' else None

# 训练主逻辑
def main():
    train_dl, val_dl = init_dataloader()
    best_val_loss = float('inf')
    # 初始化日志文件
    log_file = open(os.path.join(LOG_SAVE_DIR, 'train_log.txt'), 'w', encoding='utf-8')
    log_file.write("Epoch,Train_MSE,Train_SSIM,Train_ZConti,Train_Total,Val_MSE,Val_SSIM,Val_ZConti,Val_Total\n")
    print(f"===== 训练开始 | 设备：{DEVICE} | LNN改进版基底 | 训练样本：{len(train_dl.dataset)} | 验证样本：{len(val_dl.dataset)} =====")

    for epoch in range(1, EPOCHS+1):
        # 训练阶段
        model.train()
        train_loss = {'mse':0, 'ssim':0, 'z_conti':0, 'total':0}
        train_bar = tqdm(train_dl, desc=f"Epoch {epoch}/{EPOCHS} [Train]")
        for data, label in train_bar:
            xy_sparse, xz_sparse, label = data['xy_sparse'].to(DEVICE), data['xz_sparse'].to(DEVICE), label.to(DEVICE)
            optimizer.zero_grad()

            # 前向传播（混合/普通精度）
            if scaler:
                with autocast(dtype=torch.float16):
                    output = model(xy_sparse, xz_sparse)
                    loss, loss_dict = total_loss(output, label)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                output = model(xy_sparse, xz_sparse)
                loss, loss_dict = total_loss(output, label)
                loss.backward()
                optimizer.step()

            # 累计损失
            for k in train_loss: train_loss[k] += loss_dict[k]
            train_bar.set_postfix({k:f"{v:.6f}" for k,v in loss_dict.items()})

        # 训练损失平均
        train_loss = {k:v/len(train_dl) for k,v in train_loss.items()}
        lr_scheduler.step()

        # 验证阶段
        val_loss = None
        if epoch % SAVE_INTERVAL == 0:
            model.eval()
            val_loss = {'mse':0, 'ssim':0, 'z_conti':0, 'total':0}
            with torch.no_grad():
                val_bar = tqdm(val_dl, desc=f"Epoch {epoch}/{EPOCHS} [Val]")
                for data, label in val_bar:
                    xy_sparse, xz_sparse, label = data['xy_sparse'].to(DEVICE), data['xz_sparse'].to(DEVICE), label.to(DEVICE)
                    output = model(xy_sparse, xz_sparse)
                    _, loss_dict = total_loss(output, label)
                    for k in val_loss: val_loss[k] += loss_dict[k]
                    val_bar.set_postfix({k:f"{v:.6f}" for k,v in loss_dict.items()})
            val_loss = {k:v/len(val_dl) for k,v in val_loss.items()}

            # 保存最优模型
            if val_loss['total'] < best_val_loss:
                best_val_loss = val_loss['total']
                torch.save({
                    'epoch':epoch, 'model_state_dict':model.state_dict(),
                    'optimizer_state_dict':optimizer.state_dict(), 'best_val_loss':best_val_loss
                }, os.path.join(CKPT_SAVE_DIR, 'best_model.pth'))
                print(f"===== 保存最优模型 | 验证总损失：{best_val_loss:.6f} =====")

        # 记录日志
        log_str = f"{epoch},{train_loss['mse']:.6f},{train_loss['ssim']:.6f},{train_loss['z_conti']:.6f},{train_loss['total']:.6f}"
        log_str += f",{val_loss['mse']:.6f},{val_loss['ssim']:.6f},{val_loss['z_conti']:.6f},{val_loss['total']:.6f}" if val_loss else ",,,,,"
        log_file.write(log_str + "\n")
        log_file.flush()
        # 打印训练信息
        print(f"Epoch {epoch} | 训练总损失：{train_loss['total']:.6f} | 验证总损失：{val_loss['total']:.6f}" if val_loss else f"Epoch {epoch} | 训练总损失：{train_loss['total']:.6f} | 验证总损失：---")

    # 训练结束
    log_file.close()
    torch.save(model.state_dict(), os.path.join(CKPT_SAVE_DIR, 'last_model.pth'))
    print(f"===== 训练结束 | 最优验证损失：{best_val_loss:.6f} | 模型保存至 {CKPT_SAVE_DIR} =====")

if __name__ == '__main__':
    main()