# ===================== 推理配置参数（用户仅需修改路径，其余严格匹配训练）=====================
import os
import torch
import cv2
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d, median_filter
from torch.cuda.amp import autocast

# -------------------------- 输入输出路径（用户修改此处） --------------------------
XY_SPARSE_PATHS = [  # 8张XY面切片，对应SAMPLE_Z的8个坐标，路径需真实存在
    "./data/test_sparse/xy_z15.bmp",
    "./data/test_sparse/xy_z31.bmp",
    "./data/test_sparse/xy_z47.bmp",
    "./data/test_sparse/xy_z63.bmp",
    "./data/test_sparse/xy_z79.bmp",
    "./data/test_sparse/xy_z95.bmp",
    "./data/test_sparse/xy_z111.bmp",
    "./data/test_sparse/xy_z127.bmp"
]
XZ_SPARSE_PATHS = [  # 8张XZ面切片，对应SAMPLE_Y的8个坐标，路径需真实存在
    "./data/test_sparse/xz_y15.bmp",
    "./data/test_sparse/xz_y31.bmp",
    "./data/test_sparse/xz_y47.bmp",
    "./data/test_sparse/xz_y63.bmp",
    "./data/test_sparse/xz_y79.bmp",
    "./data/test_sparse/xz_y95.bmp",
    "./data/test_sparse/xz_y111.bmp",
    "./data/test_sparse/xz_y127.bmp"
]
YZ_SPARSE_PATHS = [  # 8张YZ面切片，对应SAMPLE_X的8个坐标，路径需真实存在
    "./data/test_sparse/yz_x15.bmp",
    "./data/test_sparse/yz_x31.bmp",
    "./data/test_sparse/yz_x47.bmp",
    "./data/test_sparse/yz_x63.bmp",
    "./data/test_sparse/yz_x79.bmp",
    "./data/test_sparse/yz_x95.bmp",
    "./data/test_sparse/yz_x111.bmp",
    "./data/test_sparse/yz_x127.bmp"
]
CKPT_PATH = "./ckpt/best_model_liqnn.pth"  # LiqNN训练的最优模型路径
SAVE_DIR = "./generated_slices_liqnn/"     # 生成的128张切片保存目录（自动创建）
# -------------------------- 采样配置（与训练代码严格一致，不可修改） --------------------------
SAMPLE_Z = [15, 31, 47, 63, 79, 95, 111, 127]
SAMPLE_Y = [15, 31, 47, 63, 79, 95, 111, 127]
SAMPLE_X = [15, 31, 47, 63, 79, 95, 111, 127]
# -------------------------- 推理参数（已优化，保局部特征+去噪） --------------------------
TARGET_SIZE = (128, 128)  # 切片尺寸（固定128×128，与训练一致）
SMOOTH_Z = True           # Z方向高斯平滑（提升3D连续性，保局部特征）
SIGMA = 0.5               # 高斯平滑核系数（小系数，不破坏局部孔隙）
LOCAL_MEDIAN_FILTER = True# 局部中值滤波（新增，去背景噪声，保孔隙边缘）
MEDIAN_SIZE = 1           # 中值滤波核尺寸（1/3，小尺寸，强化局部特征）
SLICE_FMT = "bmp"         # 输出格式（bmp/png，bmp保无损）
MIXED_PRECISION = True    # 半精度推理（提速，不影响生成质量）
# -------------------------- 模型参数（与训练代码严格一致，不可修改） --------------------------
FEAT_DIM = 32
FUSION_FEAT_DIM = 96
LOCAL_FEAT_ENHANCE = True
# -------------------------- 液体神经网络（LiqNN）核心超参（与训练严格一致，不可修改） --------------------------
DT = 0.1
ALPHA = 0.8
LIQ_HIDDEN_DIM = 64
# -------------------------- 设备配置 --------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===================== 自动创建保存目录 =====================
os.makedirs(SAVE_DIR, exist_ok=True)

# ===================== 1. LiqNN核心层定义（与训练代码完全一致，不可修改）=====================
class LiqConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias, groups=groups)
        self.dt = DT
        self.alpha = ALPHA
        self.fc_in = nn.Linear(in_channels * kernel_size * kernel_size, LIQ_HIDDEN_DIM)
        self.fc_state = nn.Linear(LIQ_HIDDEN_DIM, LIQ_HIDDEN_DIM)
        self.fc_out = nn.Linear(LIQ_HIDDEN_DIM, out_channels)
        self.act = nn.Softplus(beta=1, threshold=20)
        self.register_buffer('hidden_state', torch.zeros(LIQ_HIDDEN_DIM))

    def forward(self, x):
        conv_feat = self.conv(x)
        batch_size = x.shape[0]
        feat_flat = F.avg_pool2d(conv_feat, kernel_size=conv_feat.shape[2:]).flatten(1)
        in_feat = self.act(self.fc_in(feat_flat))
        self.hidden_state = self.alpha * self.hidden_state + (1 - self.alpha) * self.act(self.fc_state(in_feat))
        dyn_weight = self.act(self.fc_out(self.hidden_state)).unsqueeze(-1).unsqueeze(-1)
        out = conv_feat * dyn_weight.expand_as(conv_feat)
        return self.act(out)
        
class LiqConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True, groups=1):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding, bias=bias, groups=groups)
        self.dt = DT
        self.alpha = ALPHA
        self.fc_in = nn.Linear(in_channels * kernel_size * kernel_size * kernel_size, LIQ_HIDDEN_DIM)
        self.fc_state = nn.Linear(LIQ_HIDDEN_DIM, LIQ_HIDDEN_DIM)
        self.fc_out = nn.Linear(LIQ_HIDDEN_DIM, out_channels)
        self.act = nn.Softplus(beta=1, threshold=20)
        self.register_buffer('hidden_state', torch.zeros(LIQ_HIDDEN_DIM))

    def forward(self, x):
        conv_feat = self.conv(x)
        batch_size = x.shape[0]
        feat_flat = F.avg_pool3d(conv_feat, kernel_size=conv_feat.shape[2:]).flatten(1)
        in_feat = self.act(self.fc_in(feat_flat))
        self.hidden_state = self.alpha * self.hidden_state + (1 - self.alpha) * self.act(self.fc_state(in_feat))
        dyn_weight = self.act(self.fc_out(self.hidden_state)).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        out = conv_feat * dyn_weight.expand_as(conv_feat)
        return self.act(out)

class LiqConvTranspose3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0, bias=True):
        super().__init__()
        self.deconv = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride, padding, output_padding, bias=bias)
        self.dt = DT
        self.alpha = ALPHA
        self.fc_in = nn.Linear(in_channels * kernel_size * kernel_size * kernel_size, LIQ_HIDDEN_DIM)
        self.fc_state = nn.Linear(LIQ_HIDDEN_DIM, LIQ_HIDDEN_DIM)
        self.fc_out = nn.Linear(LIQ_HIDDEN_DIM, out_channels)
        self.act = nn.Softplus(beta=1, threshold=20)
        self.register_buffer('hidden_state', torch.zeros(LIQ_HIDDEN_DIM))

    def forward(self, x):
        deconv_feat = self.deconv(x)
        batch_size = x.shape[0]
        feat_flat = F.avg_pool3d(deconv_feat, kernel_size=deconv_feat.shape[2:]).flatten(1)
        in_feat = self.act(self.fc_in(feat_flat))
        self.hidden_state = self.alpha * self.hidden_state + (1 - self.alpha) * self.act(self.fc_state(in_feat))
        dyn_weight = self.act(self.fc_out(self.hidden_state)).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        out = deconv_feat * dyn_weight.expand_as(deconv_feat)
        return self.act(out)

class LiqBatchNorm2d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features, eps, momentum)
        self.dt = DT
        self.alpha = ALPHA
        self.fc_gamma = nn.Linear(LIQ_HIDDEN_DIM, num_features)
        self.fc_beta = nn.Linear(LIQ_HIDDEN_DIM, num_features)
        self.fc_state = nn.Linear(num_features, LIQ_HIDDEN_DIM)
        self.act = nn.Softplus(beta=1, threshold=20)
        self.register_buffer('hidden_state', torch.zeros(LIQ_HIDDEN_DIM))

    def forward(self, x):
        bn_feat = self.bn(x)
        feat_stat = torch.cat([bn_feat.mean(dim=[0,2,3]), bn_feat.var(dim=[0,2,3])], dim=0)
        self.hidden_state = self.alpha * self.hidden_state + (1 - self.alpha) * self.act(self.fc_state(feat_stat))
        dyn_gamma = 1.0 + 0.1 * self.act(self.fc_gamma(self.hidden_state)).unsqueeze(-1).unsqueeze(-1)
        dyn_beta = 0.1 * self.act(self.fc_beta(self.hidden_state)).unsqueeze(-1).unsqueeze(-1)
        out = bn_feat * dyn_gamma + dyn_beta
        return self.act(out)

class LiqBatchNorm3d(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.bn = nn.BatchNorm3d(num_features, eps, momentum)
        self.dt = DT
        self.alpha = ALPHA
        self.fc_gamma = nn.Linear(LIQ_HIDDEN_DIM, num_features)
        self.fc_beta = nn.Linear(LIQ_HIDDEN_DIM, num_features)
        self.fc_state = nn.Linear(num_features, LIQ_HIDDEN_DIM)
        self.act = nn.Softplus(beta=1, threshold=20)
        self.register_buffer('hidden_state', torch.zeros(LIQ_HIDDEN_DIM))

    def forward(self, x):
        bn_feat = self.bn(x)
        feat_stat = torch.cat([bn_feat.mean(dim=[0,2,3,4]), bn_feat.var(dim=[0,2,3,4])], dim=0)
        self.hidden_state = self.alpha * self.hidden_state + (1 - self.alpha) * self.act(self.fc_state(feat_stat))
        dyn_gamma = 1.0 + 0.1 * self.act(self.fc_gamma(self.hidden_state)).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        dyn_beta = 0.1 * self.act(self.fc_beta(self.hidden_state)).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        out = bn_feat * dyn_gamma + dyn_beta
        return self.act(out)

# ===================== 2. 基底网络（与训练代码完全一致，不可修改）=====================
class LiqLight2dConv(nn.Module):
    def __init__(self, in_c=1, out_c=32):
        super().__init__()
        self.base = nn.Sequential(
            LiqConv2d(in_c, out_c, 3, 1, 1),
            LiqBatchNorm2d(out_c),
            nn.Softplus(beta=1, threshold=20)
        )
        self.local_enhance = nn.Sequential(
            LiqConv2d(out_c, out_c, 3, 1, 1, groups=out_c//2),
            LiqBatchNorm2d(out_c),
            nn.Softplus(beta=1, threshold=20),
            LiqConv2d(out_c, out_c, 1, 1, 0),
            LiqBatchNorm2d(out_c)
        )
        self.relu = nn.Softplus(beta=1, threshold=20)

    def forward(self, x):
        x_base = self.base(x)
        if LOCAL_FEAT_ENHANCE:
            x_local = self.local_enhance(x_base)
            x = self.relu(x_base + x_local)
        else:
            x = x_base
        return x

class LiqLight3dUNet(nn.Module):
    def __init__(self, in_c=96, out_c=96):
        super().__init__()
        self.down1 = nn.Sequential(
            LiqConv3d(in_c, out_c, 3, 1, 1, groups=in_c//3),
            LiqBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20),
            LiqConv3d(out_c, out_c, 3, 1, 1),
            LiqBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20)
        )
        self.down2 = nn.Sequential(
            LiqConv3d(out_c, out_c, 3, 2, 1, groups=out_c//3),
            LiqBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20),
            LiqConv3d(out_c, out_c, 3, 1, 1),
            LiqBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20)
        )
        self.up2 = nn.Sequential(
            LiqConvTranspose3d(out_c, out_c, 2, 2),
            LiqBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20)
        )
        self.up1 = nn.Sequential(
            LiqConv3d(out_c*2, out_c, 3, 1, 1, groups=out_c//2),
            LiqBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20)
        )
    def forward(self, x):
        d1 = self.down1(x)
        d2 = self.down2(d1)
        u2 = self.up2(d2)
        u1 = self.up1(torch.cat([d1, u2], dim=1))
        return u1

# ===================== 3. 跨切面3D注意力（与训练代码完全一致，不可修改）=====================
class CrossSliceAttention3d(nn.Module):
    def __init__(self, fusion_c=96):
        super().__init__()
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            LiqConv3d(fusion_c, fusion_c // 4, 1),
            nn.Softplus(beta=1, threshold=20),
            LiqConv3d(fusion_c // 4, fusion_c, 1),
            nn.Sigmoid()
        )
        self.sa_z = nn.Sequential(LiqConv3d(fusion_c, 1, 3, 1, 1, padding_mode='replicate'), nn.Sigmoid())
        self.sa_x = nn.Sequential(LiqConv3d(fusion_c, 1, 3, 1, 1, padding_mode='replicate'), nn.Sigmoid())
        self.sa_y = nn.Sequential(LiqConv3d(fusion_c, 1, 3, 1, 1, padding_mode='replicate'), nn.Sigmoid())
        self.conv1x1 = LiqConv3d(fusion_c, fusion_c, 1)

    def forward(self, x):
        ca_weight = self.ca(x)
        sa_z_weight = self.sa_z(x)
        sa_x_weight = self.sa_x(x)
        sa_y_weight = self.sa_y(x)
        x_att = x * ca_weight * (sa_z_weight + sa_x_weight + sa_y_weight) / 3
        return self.conv1x1(x_att) + x

# ===================== 4. 端到端核心模型（与训练代码完全一致，不可修改）=====================
class Sparse2FullSlice(nn.Module):
    def __init__(self, feat_dim=32, fusion_feat_dim=96, 
                 sample_z=[15,31,47,63,79,95,111,127], 
                 sample_y=[15,31,47,63,79,95,111,127], 
                 sample_x=[15,31,47,63,79,95,111,127]):
        super().__init__()
        self.sample_z = torch.tensor(sample_z).long().to(DEVICE)
        self.sample_y = torch.tensor(sample_y).long().to(DEVICE)
        self.sample_x = torch.tensor(sample_x).long().to(DEVICE)
        
        self.conv2d_xy = LiqLight2dConv(1, feat_dim)
        self.conv2d_xz = LiqLight2dConv(1, feat_dim)
        self.conv2d_yz = LiqLight2dConv(1, feat_dim)
        
        self.emb_z = nn.Embedding(128, feat_dim).to(DEVICE)
        self.emb_y = nn.Embedding(128, feat_dim).to(DEVICE)
        self.emb_x = nn.Embedding(128, feat_dim).to(DEVICE)
        
        self.conv3d_smooth = LiqConv3d(feat_dim, feat_dim, 3, 1, 1, groups=feat_dim)
        
        self.gate_z = nn.Sequential(nn.AdaptiveAvgPool3d((1,128,128)), LiqConv3d(fusion_feat_dim, fusion_feat_dim, 1), nn.Sigmoid())
        self.gate_x = nn.Sequential(nn.AdaptiveAvgPool3d((128,128,1)), LiqConv3d(fusion_feat_dim, fusion_feat_dim, 1), nn.Sigmoid())
        self.gate_y = nn.Sequential(nn.AdaptiveAvgPool3d((128,1,128)), LiqConv3d(fusion_feat_dim, fusion_feat_dim, 1), nn.Sigmoid())
        
        self.light3dunet = LiqLight3dUNet(fusion_feat_dim, fusion_feat_dim)
        self.cross_slice_attention = CrossSliceAttention3d(fusion_feat_dim)
        
        self.conv3d_compress = LiqConv3d(fusion_feat_dim, 1, 1)
        self.conv2d_final = nn.Sequential(
            LiqConv2d(1,16,3,1,1, padding_mode='replicate'),
            nn.ReLU(inplace=True),
            LiqConv2d(16,1,3,1,1, padding_mode='replicate'),
            nn.Sigmoid()
        )

    def forward(self, xy_sparse, xz_sparse, yz_sparse):
        B = xy_sparse.shape[0]
        f_xy = self.conv2d_xy(xy_sparse.flatten(0,1)).unflatten(0, (B,8))
        f_xz = self.conv2d_xz(xz_sparse.flatten(0,1)).unflatten(0, (B,8))
        f_yz = self.conv2d_yz(yz_sparse.flatten(0,1)).unflatten(0, (B,8))
        
        emb_z = self.emb_z(self.sample_z).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
        emb_y = self.emb_y(self.sample_y).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
        emb_x = self.emb_x(self.sample_x).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
        f_xy, f_xz, f_yz = f_xy + emb_z, f_xz + emb_y, f_yz + emb_x
        
        f_xy = F.interpolate(f_xy.permute(0,2,1,3,4), (128,128,128), mode='trilinear', align_corners=False)
        f_xz = F.interpolate(f_xz.permute(0,2,1,3,4), (128,128,128), mode='trilinear', align_corners=False)
        f_yz = F.interpolate(f_yz.permute(0,2,1,3,4), (128,128,128), mode='trilinear', align_corners=False)
        
        f_xy, f_xz, f_yz = self.conv3d_smooth(f_xy), self.conv3d_smooth(f_xz), self.conv3d_smooth(f_yz)
        
        f_concat = torch.cat([f_xy, f_xz, f_yz], dim=1)
        gate_z_weight = self.gate_z(f_concat)
        gate_x_weight = self.gate_x(f_concat)
        gate_y_weight = self.gate_y(f_concat)
        f_fusion_shallow = f_concat * (gate_z_weight + gate_x_weight + gate_y_weight) / 3
        
        base_deep = self.light3dunet(f_fusion_shallow)
        
        f_ortho = torch.cat([f_xy, f_xz, f_yz], dim=1)
        f_ortho_att = self.cross_slice_attention(f_ortho)
        f_fusion_deep = base_deep + f_ortho_att
        
        f_compress = self.conv3d_compress(f_fusion_deep).squeeze(1)
        output = [self.conv2d_final(f_compress[:,z:z+1,:,:]) for z in range(128)]
        return torch.stack(output, dim=1)

# ===================== 5. 模型初始化与权重加载（适配LiqNN检查点，稳定加载）=====================
model = Sparse2FullSlice(FEAT_DIM, FUSION_FEAT_DIM, SAMPLE_Z, SAMPLE_Y, SAMPLE_X).to(DEVICE)
# 加载LiqNN模型权重，适配多GPU/单GPU保存格式
ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
if 'model_state_dict' in ckpt:
    model.load_state_dict(ckpt['model_state_dict'])
    best_val_loss = ckpt.get('best_val_loss', 0.0)
else:
    model.load_state_dict(ckpt)
    best_val_loss = 0.0
model.eval()  # 推理模式，固定动态层状态
print(f"===== 液体神经网络（LiqNN）模型加载完成 | 训练最优验证损失：{best_val_loss:.6f} =====")
print(f"===== 局部特征增强：{LOCAL_FEAT_ENHANCE} | 设备：{DEVICE} =====")

# ===================== 6. 稀疏切片预处理（保局部特征，严格归一化）=====================
def load_sparse_slices(slice_paths):
    """加载并预处理8张稀疏切片 → [1,8,1,128,128] 0~1张量，保局部特征"""
    slices = []
    for path in slice_paths:
        assert os.path.exists(path), f"切片文件不存在：{path}，请检查路径"
        # 加载灰度图，保留原始像素信息
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        # 尺寸校验（最近邻插值，保孔隙结构/局部特征，不做双线性）
        if img.shape != TARGET_SIZE:
            img = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_NEAREST)
        # 归一化0~1，适配LiqNN输入，保局部特征分布
        img = torch.from_numpy(img).float() / 255.0
        slices.append(img)
    # 堆叠为模型输入格式，增加批次/通道维度
    return torch.stack(slices, dim=0).unsqueeze(0).unsqueeze(2).to(DEVICE)

# 加载三正交稀疏切片（XY/XZ/YZ）
xy_sparse = load_sparse_slices(XY_SPARSE_PATHS)
xz_sparse = load_sparse_slices(XZ_SPARSE_PATHS)
yz_sparse = load_sparse_slices(YZ_SPARSE_PATHS)
print(f"===== 稀疏切片加载完成 | XY面8张 | XZ面8张 | YZ面8张 | 尺寸：{TARGET_SIZE} =====")

# ===================== 7. 轻量化推理（混合精度，提速不损质）=====================
with torch.no_grad():
    if MIXED_PRECISION and DEVICE.type == 'cuda':
        with autocast(dtype=torch.float16):
            output = model(xy_sparse, xz_sparse, yz_sparse)
    else:
        output = model(xy_sparse, xz_sparse, yz_sparse)
# 转换为CPU数组 [128,128,128] 0~1，释放GPU显存
output = output.squeeze(0).squeeze(1).cpu().numpy()
print(f"===== LiqNN模型推理完成 | 生成128×128×128特征体 | 开始后处理（保局部特征） =====")

# ===================== 8. 后处理（核心优化：修复NaN/Inf+自适应二值化+局部去噪）=====================
def post_process(output):
    """
    优化版后处理流程：清理NaN/Inf → 0~1裁剪 → 0~255 → Z高斯平滑 → 局部中值滤波 → Otsu自适应二值化
    新增：数值稳定性保障，解决invalid value警告
    """
    # 关键修复：清理NaN/Inf无效值，替换为合理值（nan→0，inf→1）
    output = np.nan_to_num(output, nan=0.0, posinf=1.0, neginf=0.0)
    # 关键修复：强制裁剪到0~1范围，避免超出uint8取值区间
    output = np.clip(output, 0.0, 1.0)
    
    # 步骤1：还原为0~255 uint8，保留原始生成信息
    output = (output * 255).astype(np.uint8)
    
    # 步骤2：Z方向高斯平滑，提升3D连续性，不破坏局部孔隙
    if SMOOTH_Z:
        output = gaussian_filter1d(output, sigma=SIGMA, axis=0)
        output = np.clip(output, 0, 255).astype(np.uint8)
    
    # 步骤3：局部中值滤波，去背景噪声，保孔隙边缘/局部特征
    if LOCAL_MEDIAN_FILTER:
        output = median_filter(output, size=(1, MEDIAN_SIZE, MEDIAN_SIZE))  # 仅在XY面滤波，保Z连续性
        output = np.clip(output, 0, 255).astype(np.uint8)
    
    # 步骤4：Otsu大津法自适应二值化（替换固定阈值，核心优化，保孔隙度）
    output_bin = np.zeros_like(output)
    for z in range(output.shape[0]):
        _, thresh = cv2.threshold(output[z], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        output_bin[z] = thresh
    
    return output_bin

# 执行后处理，生成最终二值化切片
output_imgs = post_process(output)
print(f"===== 切片后处理完成 | 已执行：Z平滑+局部中值滤波+Otsu自适应二值化 =====")

# ===================== 9. 保存生成的切片（无损保存，修复BMP参数报错）=====================
def save_generated_slices(imgs):
    """保存128张二值化切片，命名：000.bmp ~ 127.bmp，修复OpenCV BMP参数报错"""
    for z in range(128):
        slice_name = f"{z:03d}.{SLICE_FMT}"
        slice_path = os.path.join(SAVE_DIR, slice_name)
        # 关键修复：BMP无损无质量参数，仅PNG指定压缩参数
        if SLICE_FMT == 'png':
            # PNG格式：无损压缩（参数0）
            cv2.imwrite(slice_path, imgs[z, :, :], [cv2.IMWRITE_PNG_COMPRESSION, 0])
        else:
            # BMP格式：直接保存，无需额外参数（默认无损）
            cv2.imwrite(slice_path, imgs[z, :, :])
    print(f"===== 128张二值化切片生成完成 | 保存目录：{SAVE_DIR} =====")
    print(f"===== 切片命名规则：000.{SLICE_FMT} ~ 127.{SLICE_FMT}（Z方向顺序，适配三维重建） =====")

# 保存切片
save_generated_slices(output_imgs)

# ===================== 三维重建软件导入提示（Avizo/ParaView/Mimics）=====================
print("\n===== 三维重建软件导入步骤（保证孔隙3D结构完整） =====")
print("1. 打开软件 → File → Import → Image Sequence")
print("2. 选择生成的切片文件夹：", SAVE_DIR)
print("3. 导入参数：像素类型=8位灰度，尺寸=128×128×128，间距=1:1:1")
print("4. 直接进行三维可视化、孔隙定量分析（孔隙度/孔径/连通性）等操作")
print("5. 若需优化3D形态，可在软件中执行「小连通域去除」（保留>2像素的孔隙，去噪声）")