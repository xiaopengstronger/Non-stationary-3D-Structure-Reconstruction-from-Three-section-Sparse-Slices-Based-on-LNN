# ===================== 训练配置参数（用户仅需确认路径，无需修改其他）=====================
import os
import torch
import h5py
import numpy as np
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
# -------------------------- 采样配置（与推理严格一致） --------------------------
SAMPLE_Z =  [15, 31, 47, 63, 79, 95, 111, 127]  # XY面稀疏采样Z坐标
SAMPLE_Y =  [15, 31, 47, 63, 79, 95, 111, 127]  # XZ面稀疏采样Y坐标
SAMPLE_X =  [15, 31, 47, 63, 79, 95, 111, 127]  # YZ面稀疏采样X坐标
# -------------------------- 训练超参（已优化，适配三正交+局部特征增强） --------------------------
EPOCHS = 400               # 训练轮数（适配高维特征，保证收敛）
BATCH_SIZE = 1             # 批次大小（16G单卡=1，32G=2，不建议更大）
LR = 5e-5                  # 低学习率，避免高维特征震荡，提升收敛性
WEIGHT_DECAY = 2e-5        # 增强权重衰减，小样本抗过拟合
SAVE_INTERVAL = 5          # 每N轮验证一次并保存
MIXED_PRECISION = True     # 混合精度训练（必开，省显存，不影响精度）
# -------------------------- 模型参数（强化局部特征，三正交专属） --------------------------
FEAT_DIM = 32              # 基础特征通道数（保证局部特征细粒度）
FUSION_FEAT_DIM = 96       # 融合特征通道数：32*3（三切面），固定不变
LOCAL_FEAT_ENHANCE = True  # 局部特征增强开关（已开启，核心优化）
# -------------------------- 液体神经网络（LiqNN）核心超参（动态特性控制） --------------------------
DT = 0.1                   # 时间步长，控制动态参数更新速度（越小越稳定）
ALPHA = 0.8                # 衰减系数，平衡历史状态与当前输入（0~1，越大历史影响越强）
LIQ_HIDDEN_DIM = 64        # 液体神经元隐藏维度，控制动态表达能力
# -------------------------- 设备配置 --------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ===================== 自动创建目录 =====================
os.makedirs(CKPT_SAVE_DIR, exist_ok=True)
os.makedirs(LOG_SAVE_DIR, exist_ok=True)

# ===================== 1. 数据集定义（增强数据增强，保结构+提多样性）=====================
# 三维体素数据增强（刚性变换，保孔隙结构，新增绕X/Y轴旋转+随机平移）
class VoxelTransform:
    def __call__(self, voxel):
        # 随机翻转（Z/Y/X轴，保局部孔隙形态）
        if torch.rand(1) > 0.5:
            voxel = voxel.flip(1)
        if torch.rand(1) > 0.5:
            voxel = voxel.flip(2)
        if torch.rand(1) > 0.5:
            voxel = voxel.flip(3)
        # 随机旋转90°倍数（绕X/Y/Z三轴，原仅Z轴，增强样本多样性）
        rot_axis = torch.randint(0, 3, (1,)).item()  # 0:Z轴,1:Y轴,2:X轴
        rot_k = torch.randint(0, 4, (1,)).item()
        if rot_axis == 0:
            voxel = torch.rot90(voxel, k=rot_k, dims=[2, 3])  # 绕Z轴（原有）
        elif rot_axis == 1:
            voxel = torch.rot90(voxel, k=rot_k, dims=[1, 3])  # 绕Y轴（新增）
        else:
            voxel = torch.rot90(voxel, k=rot_k, dims=[1, 2])  # 绕X轴（新增）
        # 随机平移（-2~2个像素，保结构，避免孔隙偏移过大，新增）
        shift = torch.randint(-2, 3, (3,)).tolist()  # Z/Y/X方向平移量
        voxel = torch.roll(voxel, shifts=shift, dims=[1,2,3])
        return voxel

# 三维体素数据集类（三正交输入，XY/XZ/YZ三切面生成）
class Voxel2SliceDataset(Dataset):
    def __init__(self, voxel_dir, sample_z, sample_y, sample_x, transform=None):
        self.voxel_paths = [os.path.join(voxel_dir, f) for f in os.listdir(voxel_dir) if f.endswith('.h5')]
        assert len(self.voxel_paths) > 0, f"体素文件夹{voxel_dir}无.h5文件，请检查路径"
        self.sample_z = sample_z
        self.sample_y = sample_y
        self.sample_x = sample_x
        self.transform = transform

    def load_voxel(self, path):
        # 加载.h5体素 → [1,128,128,128]，归一化0~1，保局部特征
        with h5py.File(path, 'r') as f:
            voxel = f['voxel'][:]
        assert voxel.shape == (128,128,128), f"体素{path}尺寸错误，需严格128×128×128"
        voxel = torch.from_numpy(voxel).float()
        if voxel.max() > 1.0:
            voxel = voxel / 255.0  # 归一化到0~1，适配LiqNN输入
        return voxel.unsqueeze(0)

    def __getitem__(self, idx):
        voxel = self.load_voxel(self.voxel_paths[idx])
        if self.transform is not None:
            voxel = self.transform(voxel)
        # 生成三正交输入：XY/XZ/YZ各8张稀疏切片 [8,1,128,128]，保留原始局部特征
        xy_sparse = torch.stack([voxel[0, z, :, :] for z in self.sample_z], dim=0).unsqueeze(1)
        xz_sparse = torch.stack([voxel[0, :, y, :] for y in self.sample_y], dim=0).unsqueeze(1)
        yz_sparse = torch.stack([voxel[0, :, :, x] for x in self.sample_x], dim=0).unsqueeze(1)
        # 生成标签：128张完整XY切片 [128,1,128,128]
        label = voxel.squeeze(0).unsqueeze(1)
        return {'xy_sparse': xy_sparse, 'xz_sparse': xz_sparse, 'yz_sparse': yz_sparse}, label

    def __len__(self):
        return len(self.voxel_paths)

# 初始化数据加载器（三正交输入，多线程加速）
def init_dataloader():
    train_dataset = Voxel2SliceDataset(TRAIN_VOXEL_PATH, SAMPLE_Z, SAMPLE_Y, SAMPLE_X, VoxelTransform())
    val_dataset = Voxel2SliceDataset(VAL_VOXEL_PATH, SAMPLE_Z, SAMPLE_Y, SAMPLE_X, None)
    train_dl = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_dl = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    return train_dl, val_dl

# ===================== 2. LiqNN核心层定义（液体网络动态运算，原生Torch封装）=====================
class LiqConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=bias, groups=groups)
        self.dt = DT
        self.alpha = ALPHA
        # 修正：输入维度改为out_channels（卷积输出通道数），匹配feat_flat的实际维度
        self.fc_in = nn.Linear(out_channels, LIQ_HIDDEN_DIM)  # 原：in_channels * kernel_size * kernel_size
        self.fc_state = nn.Linear(LIQ_HIDDEN_DIM, LIQ_HIDDEN_DIM)
        self.fc_out = nn.Linear(LIQ_HIDDEN_DIM, out_channels)
        self.act = nn.Softplus(beta=1, threshold=20)
        self.register_buffer('hidden_state', torch.zeros(LIQ_HIDDEN_DIM))
    
    # forward方法完全不变，无需修改
    def forward(self, x):
        conv_feat = self.conv(x)
        batch_size = x.shape[0]
        feat_flat = F.avg_pool2d(conv_feat, kernel_size=conv_feat.shape[2:]).flatten(1)
        in_feat = self.act(self.fc_in(feat_flat))  # 现在维度完全匹配
        self.hidden_state = self.alpha * self.hidden_state + (1 - self.alpha) * self.act(self.fc_state(in_feat))
        dyn_weight = self.act(self.fc_out(self.hidden_state)).unsqueeze(-1).unsqueeze(-1)
        out = conv_feat * dyn_weight.expand_as(conv_feat)
        return self.act(out)

class LiqConv3d(nn.Module):
    """液体神经网络3D卷积层：适配3D特征提取，与2D层保持动态一致性"""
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
    """液体神经网络3D反卷积层：适配3D上采样，恢复特征空间"""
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
    """液体神经网络2D批归一化：动态调制归一化参数，提升自适应能力"""
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.bn = nn.BatchNorm2d(num_features, eps, momentum)
        self.dt = DT
        self.alpha = ALPHA
        # 动态调制γ/β参数
        self.fc_gamma = nn.Linear(LIQ_HIDDEN_DIM, num_features)
        self.fc_beta = nn.Linear(LIQ_HIDDEN_DIM, num_features)
        self.fc_state = nn.Linear(num_features, LIQ_HIDDEN_DIM)
        self.act = nn.Softplus(beta=1, threshold=20)
        self.register_buffer('hidden_state', torch.zeros(LIQ_HIDDEN_DIM))

    def forward(self, x):
        bn_feat = self.bn(x)
        # 提取批次统计特征，更新液体状态
        feat_stat = torch.cat([bn_feat.mean(dim=[0,2,3]), bn_feat.var(dim=[0,2,3])], dim=0)
        self.hidden_state = self.alpha * self.hidden_state + (1 - self.alpha) * self.act(self.fc_state(feat_stat))
        # 动态生成归一化参数
        dyn_gamma = 1.0 + 0.1 * self.act(self.fc_gamma(self.hidden_state)).unsqueeze(-1).unsqueeze(-1)
        dyn_beta = 0.1 * self.act(self.fc_beta(self.hidden_state)).unsqueeze(-1).unsqueeze(-1)
        # 动态调制输出
        out = bn_feat * dyn_gamma + dyn_beta
        return self.act(out)

class LiqBatchNorm3d(nn.Module):
    """液体神经网络3D批归一化：适配3D特征，与2D层保持动态逻辑"""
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

# ===================== 3. 基底网络（强化局部特征提取，核心优化）=====================
# LiqNN版轻量2D卷积（增强局部特征：多层卷积+残差连接，细化切片局部孔隙）
class LiqLight2dConv(nn.Module):
    def __init__(self, in_c=1, out_c=32):
        super().__init__()
        # 基础层（替换为LiqNN层）
        self.base = nn.Sequential(
            LiqConv2d(in_c, out_c, 3, 1, 1),
            LiqBatchNorm2d(out_c),
            nn.Softplus(beta=1, threshold=20)
        )
        # 局部特征增强层（新增：多层卷积+残差，捕捉微小孔隙/边缘）
        self.local_enhance = nn.Sequential(
            LiqConv2d(out_c, out_c, 3, 1, 1, groups=out_c//2),  # 分组卷积，保局部特征
            LiqBatchNorm2d(out_c),
            nn.Softplus(beta=1, threshold=20),
            LiqConv2d(out_c, out_c, 1, 1, 0),  # 1x1卷积融合，不破坏局部
            LiqBatchNorm2d(out_c)
        )
        self.relu = nn.Softplus(beta=1, threshold=20)

    def forward(self, x):
        x_base = self.base(x)
        if LOCAL_FEAT_ENHANCE:
            x_local = self.local_enhance(x_base)
            x = self.relu(x_base + x_local)  # 残差连接，保留原始特征+增强局部
        else:
            x = x_base
        return x

# LiqNN版轻量化3D UNet（增强局部特征：分组卷积+深层细化，捕捉3D局部孔隙连通性）
class LiqLight3dUNet(nn.Module):
    def __init__(self, in_c=96, out_c=96):
        super().__init__()
        # 下采样1：增强局部，分组卷积+多层细化（替换为LiqNN层）
        self.down1 = nn.Sequential(
            LiqConv3d(in_c, out_c, 3, 1, 1, groups=in_c//3),  # 分组卷积，保局部
            LiqBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20),
            LiqConv3d(out_c, out_c, 3, 1, 1),
            LiqBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20)
        )
        # 下采样2：步幅2下采样，保留深层局部特征（替换为LiqNN层）
        self.down2 = nn.Sequential(
            LiqConv3d(out_c, out_c, 3, 2, 1, groups=out_c//3),
            LiqBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20),
            LiqConv3d(out_c, out_c, 3, 1, 1),
            LiqBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20)
        )
        # 上采样2：LiqNN反卷积，恢复局部特征空间（替换为LiqNN层）
        self.up2 = nn.Sequential(
            LiqConvTranspose3d(out_c, out_c, 2, 2),
            LiqBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20)
        )
        # 上采样1：融合跳连特征，强化局部特征互补（替换为LiqNN层）
        self.up1 = nn.Sequential(
            LiqConv3d(out_c*2, out_c, 3, 1, 1, groups=out_c//2),
            LiqBatchNorm3d(out_c),
            nn.Softplus(beta=1, threshold=20)
        )
    def forward(self, x):
        d1 = self.down1(x)  # 保留浅层局部特征
        d2 = self.down2(d1)  # 提取深层局部特征
        u2 = self.up2(d2)    # 恢复特征尺寸
        u1 = self.up1(torch.cat([d1, u2], dim=1))  # 跳连融合，不丢失局部特征
        return u1

# ===================== 4. 跨切面3D注意力（三正交专属，特征自适应融合）=====================
# 升级为跨切面注意力：融合三正交特征，自适应分配权重，强化局部有效特征
class CrossSliceAttention3d(nn.Module):
    def __init__(self, fusion_c=96):
        super().__init__()
        # 通道注意力：学习三切面特征的通道权重，过滤冗余通道
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            LiqConv3d(fusion_c, fusion_c // 4, 1),  # 替换为LiqConv3d
            nn.Softplus(beta=1, threshold=20),
            LiqConv3d(fusion_c // 4, fusion_c, 1),  # 替换为LiqConv3d
            nn.Sigmoid()
        )
        # 空间注意力：分别学习X/Y/Z三个方向的局部空间权重，增强孔隙局部特征
        self.sa_z = nn.Sequential(
            nn.ReplicationPad3d((1, 1, 1, 1, 1, 1)),  # 3D复制填充，全维度填1
            LiqConv3d(fusion_c, 1, 3, 1, 0),          # 卷积padding设0，避免重复填充
            nn.Sigmoid()
        )
        self.sa_x = nn.Sequential(
            nn.ReplicationPad3d((1, 1, 1, 1, 1, 1)),  # 3D全维度复制填充，和原padding=1效果一致
            LiqConv3d(fusion_c, 1, 3, 1, 0),          # 卷积padding设0，避免重复填充
            nn.Sigmoid()
        )
        self.sa_y = nn.Sequential(
            nn.ReplicationPad3d((1, 1, 1, 1, 1, 1)),  # 3D全维度复制填充，和原padding=1效果一致
            LiqConv3d(fusion_c, 1, 3, 1, 0),          # 卷积padding设0，避免重复填充
            nn.Sigmoid()
        )
        # 局部特征增强：1x1液体卷积细化注意力权重
        self.conv1x1 = LiqConv3d(fusion_c, fusion_c, 1)

    def forward(self, x):
        # x: 三切面融合特征 [B,96,128,128,128]
        ca_weight = self.ca(x)  # 通道权重 [B,96,1,1,1]
        sa_z_weight = self.sa_z(x)  # Z方向空间权重 [B,1,128,128,128]
        sa_x_weight = self.sa_x(x)  # X方向空间权重 [B,1,128,128,128]
        sa_y_weight = self.sa_y(x)  # Y方向空间权重 [B,1,128,128,128]
        # 融合通道+空间权重，自适应增强局部有效特征
        x_att = x * ca_weight * (sa_z_weight + sa_x_weight + sa_y_weight) / 3
        # 细化局部特征，输出增强后的融合特征
        return self.conv1x1(x_att) + x  # 残差连接，保原始特征

# ===================== 5. 端到端核心模型（三正交+局部特征增强，LiqNN最终版）=====================
class Sparse2FullSlice(nn.Module):
    def __init__(self, feat_dim=32, fusion_feat_dim=96, 
                 sample_z=[15,31,47,63,79,95,111,127], 
                 sample_y=[15,31,47,63,79,95,111,127], 
                 sample_x=[15,31,47,63,79,95,111,127]):
        super().__init__()
        self.sample_z = torch.tensor(sample_z).long().to(DEVICE)
        self.sample_y = torch.tensor(sample_y).long().to(DEVICE)
        self.sample_x = torch.tensor(sample_x).long().to(DEVICE)
        
        # 三正交2D特征提取器（均替换为LiqNN版，保证一致性）
        self.conv2d_xy = LiqLight2dConv(1, feat_dim)
        self.conv2d_xz = LiqLight2dConv(1, feat_dim)
        self.conv2d_yz = LiqLight2dConv(1, feat_dim)
        
        # 坐标嵌入（保留位置信息，对局部特征空间定位至关重要）
        self.emb_z = nn.Embedding(128, feat_dim).to(DEVICE)
        self.emb_y = nn.Embedding(128, feat_dim).to(DEVICE)
        self.emb_x = nn.Embedding(128, feat_dim).to(DEVICE)
        
        # 3D平滑（液体分组卷积，保局部特征，去噪不破坏孔隙）
        self.conv3d_smooth = LiqConv3d(feat_dim, feat_dim, 3, 1, 1, groups=feat_dim)
        
        # 三方向门控（新增X/Y门控，过滤三切面冗余信息，强化局部有效特征）
        self.gate_z = nn.Sequential(nn.AdaptiveAvgPool3d((1,128,128)), LiqConv3d(fusion_feat_dim, fusion_feat_dim, 1), nn.Sigmoid())
        self.gate_x = nn.Sequential(nn.AdaptiveAvgPool3d((128,128,1)), LiqConv3d(fusion_feat_dim, fusion_feat_dim, 1), nn.Sigmoid())
        self.gate_y = nn.Sequential(nn.AdaptiveAvgPool3d((128,1,128)), LiqConv3d(fusion_feat_dim, fusion_feat_dim, 1), nn.Sigmoid())
        
        # LiqNN版3D UNet（增强局部特征，深层提取3D孔隙结构）
        self.light3dunet = LiqLight3dUNet(fusion_feat_dim, fusion_feat_dim)
        
        # 跨切面3D注意力（核心：三正交特征自适应融合，增强局部特征）
        self.cross_slice_attention = CrossSliceAttention3d(fusion_feat_dim)
        
        # 3D→2D补全（液体轻量卷积，保留局部孔隙细节，不做过多下采样）
        self.conv3d_compress = LiqConv3d(fusion_feat_dim, 1, 1)
        self.conv2d_final = nn.Sequential(
            nn.ReplicationPad2d((1, 1, 1, 1)),  # 2D复制填充，与原padding=1效果一致
            LiqConv2d(1, 16, 3, 1, 0), 
            nn.ReLU(inplace=True),
            LiqConv2d(1, 16, 3, 1, 0), 
            nn.Sigmoid()  # 输出0~1，适配孔隙二值化
        )

    def forward(self, xy_sparse, xz_sparse, yz_sparse):
        B = xy_sparse.shape[0]
        # Step1: 三正交切面LiqNN版2D特征提取（均增强局部特征，捕捉切片微小孔隙）
        f_xy = self.conv2d_xy(xy_sparse.flatten(0,1)).unflatten(0, (B,8))
        f_xz = self.conv2d_xz(xz_sparse.flatten(0,1)).unflatten(0, (B,8))
        f_yz = self.conv2d_yz(yz_sparse.flatten(0,1)).unflatten(0, (B,8))
        
        # Step2: 坐标嵌入（添加位置信息，保证局部特征的空间定位准确性）
        emb_z = self.emb_z(self.sample_z).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
        emb_y = self.emb_y(self.sample_y).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
        emb_x = self.emb_x(self.sample_x).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
        f_xy, f_xz, f_yz = f_xy + emb_z, f_xz + emb_y, f_yz + emb_x
        
        # Step3: 2D特征→3D特征（三线性插值，保局部特征的空间连续性）
        f_xy = F.interpolate(f_xy.permute(0,2,1,3,4), (128,128,128), mode='trilinear', align_corners=False)
        f_xz = F.interpolate(f_xz.permute(0,2,1,3,4), (128,128,128), mode='trilinear', align_corners=False)
        f_yz = F.interpolate(f_yz.permute(0,2,1,3,4), (128,128,128), mode='trilinear', align_corners=False)
        
        # Step4: 3D特征平滑（液体分组卷积，去噪同时保留局部孔隙特征）
        f_xy, f_xz, f_yz = self.conv3d_smooth(f_xy), self.conv3d_smooth(f_xz), self.conv3d_smooth(f_yz)
        
        # Step5: 三正交特征拼接 + 三方向门控（过滤冗余，强化局部有效特征）
        f_concat = torch.cat([f_xy, f_xz, f_yz], dim=1)
        gate_z_weight = self.gate_z(f_concat)
        gate_x_weight = self.gate_x(f_concat)
        gate_y_weight = self.gate_y(f_concat)
        f_fusion_shallow = f_concat * (gate_z_weight + gate_x_weight + gate_y_weight) / 3
        
        # Step6: LiqNN版3D UNet深层特征提取（增强局部，捕捉3D孔隙连通性）
        base_deep = self.light3dunet(f_fusion_shallow)
        
        # Step7: 跨切面3D注意力融合（核心：三正交特征自适应交互，增强局部特征）
        f_ortho = torch.cat([f_xy, f_xz, f_yz], dim=1)
        f_ortho_att = self.cross_slice_attention(f_ortho)
        f_fusion_deep = base_deep + f_ortho_att  # 残差融合，保深层+局部特征
        
        # Step8: 3D特征→2D切片补全（液体轻量卷积，最大程度保留局部孔隙细节）
        f_compress = self.conv3d_compress(f_fusion_deep).squeeze(1)
        output = [self.conv2d_final(f_compress[:,z:z+1,:,:]) for z in range(128)]
        return torch.stack(output, dim=1)

# 初始化三正交LiqNN优化版模型
model = Sparse2FullSlice(FEAT_DIM, FUSION_FEAT_DIM, SAMPLE_Z, SAMPLE_Y, SAMPLE_X).to(DEVICE)
print(f"===== 模型初始化完成 | 三正交LiqNN版（液体神经网络） | 局部特征增强开启 | 设备：{DEVICE} =====")

# ===================== 6. 损失函数（X/Y/Z三方向连续性，3D全约束）=====================
# Z方向连续性损失（原有）
def z_conti_loss(output):
    loss = 0.0
    for z in range(127):
        loss += nn.MSELoss()(output[:,z,:,:,:], output[:,z+1,:,:,:])
    return loss / 127

# X方向连续性损失（新增，对应YZ面，约束X方向局部孔隙连续性）
def x_conti_loss(output):
    loss = 0.0
    for x in range(127):
        loss += nn.MSELoss()(output[:,:,:,x:x+1,:], output[:,:,:,x+1:x+2,:])
    return loss / 127

# Y方向连续性损失（新增，对应XZ面，约束Y方向局部孔隙连续性）
def y_conti_loss(output):
    loss = 0.0
    for y in range(127):
        loss += nn.MSELoss()(output[:,:,:,:,y:y+1], output[:,:,:,:,y+1:y+2])
    return loss / 127

# 组合总损失（MSE为主，SSIM保纹理，三方向连续性保3D结构，权重均衡）
def total_loss(output, label):
    mse = nn.MSELoss()(output, label)  # 像素级损失，保整体结构
    ssim = 1 - StructuralSimilarityIndexMeasure(data_range=1.0).to(DEVICE)(output.flatten(0,1), label.flatten(0,1))  # 保局部纹理/孔隙形态
    z_conti = z_conti_loss(output)
    x_conti = x_conti_loss(output)
    y_conti = y_conti_loss(output)
    # 权重分配：保证损失均衡，不偏向某一项，强化局部特征约束
    total = mse + 0.3 * ssim + 0.2 * z_conti + 0.2 * x_conti + 0.2 * y_conti
    loss_dict = {'mse':mse.item(), 'ssim':1-ssim.item(), 'z_conti':z_conti.item(),
                 'x_conti':x_conti.item(), 'y_conti':y_conti.item(), 'total':total.item()}
    return total, loss_dict

# ===================== 7. 优化器、调度器、训练主逻辑（适配优化后LiqNN模型）=====================
# 优化器（AdamW，适配低学习率+权重衰减，抗过拟合）
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
# 学习率调度器（余弦退火，后期缓慢下降，保证收敛到最优解）
lr_scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
# 混合精度梯度缩放器（必开，省显存）
scaler = GradScaler() if MIXED_PRECISION and DEVICE.type == 'cuda' else None

# 训练主逻辑（保留日志，方便调参，三正交输入解包）
def main():
    train_dl, val_dl = init_dataloader()
    best_val_loss = float('inf')
    # 初始化日志文件（记录所有损失，方便分析训练过程）
    log_file = open(os.path.join(LOG_SAVE_DIR, 'train_log_liqnn.txt'), 'w', encoding='utf-8')
    log_file.write("Epoch,Train_MSE,Train_SSIM,Train_ZConti,Train_XConti,Train_YConti,Train_Total,Val_MSE,Val_SSIM,Val_ZConti,Val_XConti,Val_YConti,Val_Total\n")
    print(f"===== 训练开始 | 设备：{DEVICE} | LiqNN三正交优化版 | 训练样本：{len(train_dl.dataset)} | 验证样本：{len(val_dl.dataset)} | 局部特征增强：{LOCAL_FEAT_ENHANCE} =====")

    for epoch in range(1, EPOCHS+1):
        # 训练阶段
        model.train()
        train_loss = {'mse':0, 'ssim':0, 'z_conti':0, 'x_conti':0, 'y_conti':0, 'total':0}
        train_bar = tqdm(train_dl, desc=f"Epoch {epoch}/{EPOCHS} [Train]")
        for data, label in train_bar:
            # 解包三正交输入
            xy_sparse, xz_sparse, yz_sparse = data['xy_sparse'].to(DEVICE), data['xz_sparse'].to(DEVICE), data['yz_sparse'].to(DEVICE)
            label = label.to(DEVICE)
            optimizer.zero_grad()

            # 前向传播（混合精度，保证训练效率）
            if scaler:
                with autocast(dtype=torch.float16):
                    output = model(xy_sparse, xz_sparse, yz_sparse)
                    loss, loss_dict = total_loss(output, label)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                output = model(xy_sparse, xz_sparse, yz_sparse)
                loss, loss_dict = total_loss(output, label)
                loss.backward()
                optimizer.step()

            # 累计损失
            for k in train_loss: train_loss[k] += loss_dict[k]
            train_bar.set_postfix({k:f"{v:.6f}" for k,v in loss_dict.items()})

        # 训练损失平均
        train_loss = {k:v/len(train_dl) for k,v in train_loss.items()}
        lr_scheduler.step()  # 更新学习率

        # 验证阶段+模型保存
        val_loss = None
        if epoch % SAVE_INTERVAL == 0:
            model.eval()
            val_loss = {'mse':0, 'ssim':0, 'z_conti':0, 'x_conti':0, 'y_conti':0, 'total':0}
            with torch.no_grad():
                val_bar = tqdm(val_dl, desc=f"Epoch {epoch}/{EPOCHS} [Val]")
                for data, label in val_bar:
                    xy_sparse, xz_sparse, yz_sparse = data['xy_sparse'].to(DEVICE), data['xz_sparse'].to(DEVICE), data['yz_sparse'].to(DEVICE)
                    label = label.to(DEVICE)
                    output = model(xy_sparse, xz_sparse, yz_sparse)
                    _, loss_dict = total_loss(output, label)
                    for k in val_loss: val_loss[k] += loss_dict[k]
                    val_bar.set_postfix({k:f"{v:.6f}" for k,v in loss_dict.items()})
            val_loss = {k:v/len(val_dl) for k,v in val_loss.items()}

            # 保存最优模型（按验证总损失）
            if val_loss['total'] < best_val_loss:
                best_val_loss = val_loss['total']
                torch.save({
                    'epoch':epoch, 'model_state_dict':model.state_dict(),
                    'optimizer_state_dict':optimizer.state_dict(), 'best_val_loss':best_val_loss,
                    'FEAT_DIM':FEAT_DIM, 'FUSION_FEAT_DIM':FUSION_FEAT_DIM,
                    'DT':DT, 'ALPHA':ALPHA, 'LIQ_HIDDEN_DIM':LIQ_HIDDEN_DIM  # 保存LiqNN超参
                }, os.path.join(CKPT_SAVE_DIR, 'best_model_liqnn.pth'))
                print(f"===== 保存最优LiqNN模型 | 验证总损失：{best_val_loss:.6f} =====")

        # 记录日志
        log_str = f"{epoch},{train_loss['mse']:.6f},{train_loss['ssim']:.6f},{train_loss['z_conti']:.6f},{train_loss['x_conti']:.6f},{train_loss['y_conti']:.6f},{train_loss['total']:.6f}"
        if val_loss:
            log_str += f",{val_loss['mse']:.6f},{val_loss['ssim']:.6f},{val_loss['z_conti']:.6f},{val_loss['x_conti']:.6f},{val_loss['y_conti']:.6f},{val_loss['total']:.6f}"
        else:
            log_str += ",,,,,,"
        log_file.write(log_str + "\n")
        log_file.flush()

        # 打印训练信息
        if val_loss:
            print(f"Epoch {epoch} | 训练总损失：{train_loss['total']:.6f} | 验证总损失：{val_loss['total']:.6f}")
        else:
            print(f"Epoch {epoch} | 训练总损失：{train_loss['total']:.6f} | 验证总损失：---")

    # 训练结束
    log_file.close()
    torch.save(model.state_dict(), os.path.join(CKPT_SAVE_DIR, 'last_model_liqnn.pth'))
    print(f"===== 训练结束 | 最优验证损失：{best_val_loss:.6f} | LiqNN模型保存至 {CKPT_SAVE_DIR} =====")

if __name__ == '__main__':
    main()