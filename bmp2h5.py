import os
import cv2
import h5py
import numpy as np

# 配置：每组bmp的文件夹路径，以及输出h5的保存路径
BMP_GROUP_PATHS = [
    "./bmpdataset/01/",  # 第1组bmp文件夹（128张）
    "./bmpdataset/02/", 
    "./bmpdataset/03/",  # 第3组bmp文件夹（128张）
    "./bmpdataset/04/",  # 第4组bmp文件夹（128张）
    "./bmpdataset/05/",  # 第5组bmp文件夹（128张）
    "./bmpdataset/06/",  # 第6组bmp文件夹（128张）
    "./bmpdataset/07/",  # 第7组bmp文件夹（128张）
    "./bmpdataset/08/",  # 第8组bmp文件夹（128张）
    "./bmpdataset/09/",  # 第9组bmp文件夹（128张）
    "./bmpdataset/10/"  # 第10组bmp文件夹（128张）
]
H5_SAVE_DIR = "./data/train_voxel/"  # 训练集h5保存目录（验证集可后续手动移动）

# 自动创建保存目录
os.makedirs(H5_SAVE_DIR, exist_ok=True)

def bmp_group_to_h5(bmp_dir, save_path):
    """把一组128张bmp转成128×128×128的h5体素文件"""
    # 按Z顺序读取bmp（slice_000.bmp → slice_127.bmp）
    bmp_files = sorted([f for f in os.listdir(bmp_dir) if f.endswith('.bmp')],
                       key=lambda x: int(x.split('_')[-1].split('.')[0]))
    assert len(bmp_files) == 128, f"每组必须有128张bmp，当前组有{len(bmp_files)}张"

    # 堆叠成三维体素（Z,Y,X）
    voxel = []
    for bmp_file in bmp_files:
        img = cv2.imread(os.path.join(bmp_dir, bmp_file), cv2.IMREAD_GRAYSCALE)
        assert img.shape == (128,128), f"bmp尺寸错误，需为128×128：{bmp_file}"
        voxel.append(img)
    voxel = np.stack(voxel, axis=0)  # 形状：(128,128,128)

    # 保存为h5文件
    with h5py.File(save_path, 'w') as f:
        f.create_dataset('voxel', data=voxel, dtype=np.uint8)
    print(f"✅ 转换完成：{save_path} | 体素尺寸：{voxel.shape}")

# 批量转换所有组
for i, bmp_dir in enumerate(BMP_GROUP_PATHS):
    h5_path = os.path.join(H5_SAVE_DIR, f"voxel_{i+1}.h5")
    bmp_group_to_h5(bmp_dir, h5_path)