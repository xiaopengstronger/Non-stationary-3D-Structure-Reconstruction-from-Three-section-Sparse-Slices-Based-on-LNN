# ===================== 推理配置参数（用户仅需修改这部分）=====================
import os
import torch
import cv2
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from torch.cuda.amp import autocast

# -------------------------- 输入输出路径 --------------------------
XY_SPARSE_PATHS = [  # 8张XY面切片，对应SAMPLE_Z的8个坐标
    "./data/test_sparse/xy_z15.bmp",
    "./data/test_sparse/xy_z31.bmp",
    "./data/test_sparse/xy_z47.bmp",
    "./data/test_sparse/xy_z63.bmp",
    "./data/test_sparse/xy_z79.bmp",
    "./data/test_sparse/xy_z95.bmp",
    "./data/test_sparse/xy_z111.bmp",
    "./data/test_sparse/xy_z127.bmp"
]
XZ_SPARSE_PATHS = [  # 8张XZ面切片，对应SAMPLE_Y的8个坐标
    "./data/test_sparse/xz_y15.bmp",
    "./data/test_sparse/xz_y31.bmp",
    "./data/test_sparse/xz_y47.bmp",
    "./data/test_sparse/xz_y63.bmp",
    "./data/test_sparse/xz_y79.bmp",
    "./data/test_sparse/xz_y95.bmp",
    "./data/test_sparse/xz_y111.bmp",
    "./data/test_sparse/xz_y127.bmp"
]
CKPT_PATH = "./ckpt/best_model.pth"  # LNN版训练的最优模型
SAVE_DIR = "./generated_slices/"     # 生成的128张切片保存目录
# -------------------------- 采样配置（必须与训练一致） --------------------------
SAMPLE_Z = [15, 31, 47, 63, 79, 95, 111, 127]
SAMPLE_Y = [15, 31, 47, 63, 79, 95, 111, 127]
# -------------------------- 推理参数 --------------------------
TARGET_SIZE = (128, 128)  # 切片尺寸（固定128×128）
SMOOTH_Z = True           # Z方向高斯平滑（提升连续性）
SIGMA = 0.5               # 平滑核系数
SLICE_FMT = "bmp"         # 输出格式
BIN_THRESHOLD = 127       # 二值化阈值
MIXED_PRECISION = True    # 半精度推理（提速）
# -------------------------- 模型参数（必须与训练一致） --------------------------
FEAT_DIM = 32
FUSION_FEAT_DIM = 64
# -------------------------- 设备配置 --------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# LNN专用参数（与训练一致）
EPS = 1e-6

# ===================== 自动创建保存目录 =====================
os.makedirs(SAVE_DIR, exist_ok=True)

# ===================== 1. LNN核心层定义（与训练代码完全一致，必须保留）=====================
class LnConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias)
        self.eps = EPS

    def forward(self, x):
        x = torch.clamp(x, min=self.eps)
        x_log = torch.log(x)
        out_log = self.conv(x_log)
        out = torch.exp(out_log)
        return out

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

class LnBatchNorm2d(nn.BatchNorm2d):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__(num_features, eps, momentum, affine, track_running_stats)
        self.eps = EPS

    def forward(self, x):
        x = torch.clamp(x, min=self.eps)
        return super().forward(torch.log(x)).exp()

class LnBatchNorm3d(nn.BatchNorm3d):
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__(num_features, eps, momentum, affine, track_running_stats)
        self.eps = EPS

    def forward(self, x):
        x = torch.clamp(x, min=self.eps)
        return super().forward(torch.log(x)).exp()

# ===================== 2. LNN版基底网络（与训练代码完全一致）=====================
class LnLight2dConv(nn.Module):
    def __init__(self, in_c=1, out_c=32):
        super().__init__()
        self.conv = nn.Sequential(
            LnConv2d(in_c, out_c, 3, 1, 1),
            LnBatchNorm2d(out_c),
            nn.Softplus(beta=1, threshold=20)
        )
    def forward(self, x): return self.conv(x)

class LnLight3dUNet(nn.Module):
    def __init__(self, in_c=64, out_c=64):
        super().__init__()
        self.down1 = nn.Sequential(
            LnConv3d(in_c, out_c, 3, 1, 1),
            LnBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20),
            LnConv3d(out_c, out_c, 3, 1, 1),
            LnBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20)
        )
        self.down2 = nn.Sequential(
            LnConv3d(out_c, out_c, 3, 2, 1),
            LnBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20),
            LnConv3d(out_c, out_c, 3, 1, 1),
            LnBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20)
        )
        self.up2 = nn.Sequential(
            LnConvTranspose3d(out_c, out_c, 2, 2),
            LnBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20)
        )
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

# ===================== 3. 原有模块（无改动）=====================
class Attention3d(nn.Module):
    def __init__(self, c=32):
        super().__init__()
        self.ca = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Conv3d(c, c, 1), nn.Sigmoid())
        self.sa_z = nn.Sequential(nn.Conv3d(c, 1, 3, 1, 1), nn.Sigmoid())
    def forward(self, x):
        return self.ca(x) * x * self.sa_z(x)

# ===================== 4. 端到端核心模型（LNN版，与训练代码完全一致）=====================
class Sparse2FullSlice(nn.Module):
    def __init__(self, feat_dim=32, fusion_feat_dim=64, sample_z=[15,31,47,63,79,95,111,127], sample_y=[15,31,47,63,79,95,111,127]):
        super().__init__()
        self.sample_z = torch.tensor(sample_z).long().to(DEVICE)
        self.sample_y = torch.tensor(sample_y).long().to(DEVICE)
        self.conv2d_xy = LnLight2dConv(1, feat_dim)
        self.conv2d_xz = LnLight2dConv(1, feat_dim)
        self.emb_z = nn.Embedding(128, feat_dim).to(DEVICE)
        self.emb_y = nn.Embedding(128, feat_dim).to(DEVICE)
        self.conv3d_smooth = nn.Conv3d(feat_dim, feat_dim, 3, 1, 1, groups=feat_dim)
        self.gate_z = nn.Sequential(nn.AdaptiveAvgPool3d((1,128,128)), nn.Conv3d(fusion_feat_dim, fusion_feat_dim, 1), nn.Sigmoid())
        self.light3dunet = LnLight3dUNet(fusion_feat_dim, fusion_feat_dim)
        self.attention = Attention3d(feat_dim)
        self.conv3d_fuse = nn.Conv3d(feat_dim, fusion_feat_dim, 1)
        self.conv3d_compress = nn.Conv3d(fusion_feat_dim, 1, 1)
        self.conv2d_final = nn.Sequential(nn.Conv2d(1,16,3,1,1), nn.ReLU(inplace=True), nn.Conv2d(16,1,3,1,1), nn.Sigmoid())

    def forward(self, xy_sparse, xz_sparse):
        B = xy_sparse.shape[0]
        f_xy = self.conv2d_xy(xy_sparse.flatten(0,1)).unflatten(0, (B,8))
        f_xz = self.conv2d_xz(xz_sparse.flatten(0,1)).unflatten(0, (B,8))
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
        output = [self.conv2d_final(f_compress[:, z:z+1, :, :]) for z in range(128)]
        return torch.stack(output, dim=1)

# ===================== 5. 模型初始化与权重加载（与原逻辑一致）=====================
model = Sparse2FullSlice(FEAT_DIM, FUSION_FEAT_DIM, SAMPLE_Z, SAMPLE_Y).to(DEVICE)
ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
# 适配仅保存权重和完整检查点两种情况
if 'model_state_dict' in ckpt:
    model.load_state_dict(ckpt['model_state_dict'])
else:
    model.load_state_dict(ckpt)
model.eval()  # 推理模式
print(f"===== LNN版模型加载完成 | 训练最优验证损失：{ckpt.get('best_val_loss', '未知'):.6f} =====")

# ===================== 6. 稀疏切片预处理+推理+后处理（与原代码完全一致，无改动）=====================
def load_sparse_slices(slice_paths):
    """加载并预处理8张稀疏切片 → [1,8,1,128,128] 0~1张量"""
    slices = []
    for path in slice_paths:
        assert os.path.exists(path), f"切片文件不存在：{path}"
        # 加载灰度图
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        # 尺寸校验（最近邻插值保结构）
        if img.shape != TARGET_SIZE:
            img = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_NEAREST)
        # 归一化0~1
        img = torch.from_numpy(img).float() / 255.0
        slices.append(img)
    # 堆叠为模型输入格式
    return torch.stack(slices, dim=0).unsqueeze(0).unsqueeze(2).to(DEVICE)

# 加载并预处理XY/XZ稀疏切片
xy_sparse = load_sparse_slices(XY_SPARSE_PATHS)
xz_sparse = load_sparse_slices(XZ_SPARSE_PATHS)
print(f"===== 稀疏切片加载完成 | XY面8张 | XZ面8张 =====")

# 轻量化推理
with torch.no_grad():
    if MIXED_PRECISION and DEVICE.type == 'cuda':
        with autocast(dtype=torch.float16):
            output = model(xy_sparse, xz_sparse)
    else:
        output = model(xy_sparse, xz_sparse)
# 转换为CPU数组 [128,128,128] 0~1
output = output.squeeze(0).squeeze(1).cpu().numpy()
print(f"===== 模型推理完成 | 生成128×128×128特征体 =====")

# 后处理（还原为8位灰度图+二值化）
def post_process(output):
    """0~1浮点数 → 0~255 uint8 → Z平滑 → 二值化"""
    # 还原为0~255
    output = (output * 255).astype(np.uint8)
    # Z方向高斯平滑（提升切片连续性）
    if SMOOTH_Z:
        output = gaussian_filter1d(output, sigma=SIGMA, axis=0)
        output = np.clip(output, 0, 255).astype(np.uint8)
    # 最后一步：二值化处理
    output = np.where(output >= BIN_THRESHOLD, 255, 0).astype(np.uint8)
    return output

# 后处理生成切片
output_imgs = post_process(output)
print(f"===== 切片后处理完成 | 已执行Z平滑+二值化 =====")

# 按Z顺序保存切片
def save_generated_slices(imgs):
    """保存128张二值化切片，命名：000.bmp ~ 127.bmp"""
    for z in range(128):
        slice_name = f"{z:03d}.{SLICE_FMT}"
        slice_path = os.path.join(SAVE_DIR, slice_name)
        cv2.imwrite(slice_path, imgs[z, :, :])
    print(f"===== 128张二值化切片生成完成 | 保存目录：{SAVE_DIR} =====")
    print(f"===== 切片命名规则：000.{SLICE_FMT} ~ 127.{SLICE_FMT}（Z方向顺序） =====")

# 保存切片
save_generated_slices(output_imgs)

# 三维重建软件导入提示
print("\n===== 三维重建软件导入步骤（Avizo/ParaView/Mimics） =====")
print("1. 打开软件 → File → Import → Image Sequence")
print("2. 选择生成的切片文件夹：", SAVE_DIR)
print("3. 软件自动按文件名顺序加载，生成128×128×128三维体素结构")
print("4. 直接进行三维可视化、分割、定量分析等操作")