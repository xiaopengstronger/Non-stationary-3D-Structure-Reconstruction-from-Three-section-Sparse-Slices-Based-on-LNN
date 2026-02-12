import os
import cv2
import numpy as np

# ===================== 路径配置（仅需确认Z方向路径，其余自动生成！）=====================
Z_SLICE_DIR = "./Z方向/"    # 你的原始Z方向切片文件夹（中文名称不变，无需修改）
Y_SLICE_DIR = "./Y方向/"    # 自动生成：Y方向切片（XZ平面，原有功能）
X_SLICE_DIR = "./X方向/"    # 【新增】自动生成：X方向切片（YZ平面，三正交所需）
TARGET_SIZE = (128, 128)   # 固定切片尺寸128×128（与训练/推理一致）
SLICE_FMT = "bmp"          # 输出格式bmp，保证二值化无压缩、无失真

def main():
    # 1. 自动创建Y/X方向输出文件夹（无需手动创建）
    os.makedirs(Y_SLICE_DIR, exist_ok=True)
    os.makedirs(X_SLICE_DIR, exist_ok=True)
    print(f"✅ 输出目录已创建/存在：{Y_SLICE_DIR} | {X_SLICE_DIR}")

    # 2. 按数字顺序读取Z方向切片（000.bmp → 127.bmp），过滤非bmp文件
    print("\n📥 正在读取Z方向切片...")
    try:
        z_slice_files = sorted(
            [f for f in os.listdir(Z_SLICE_DIR) if f.lower().endswith(f".{SLICE_FMT}")],
            key=lambda x: int(os.path.splitext(x)[0])  # 按文件名纯数字排序（000→127，兼容补零）
        )
    except FileNotFoundError:
        print(f"❌ 错误：未找到Z方向文件夹！请确认路径{Z_SLICE_DIR}存在，文件夹名是「Z方向」（中文）")
        return

    # 校验1：必须有128张切片，避免少片/多片导致体素维度错误
    if len(z_slice_files) != 128:
        print(f"❌ 错误：Z方向文件夹需严格有128张切片，当前仅找到{len(z_slice_files)}张！")
        return
    print(f"   检测到{len(z_slice_files)}张Z方向切片，开始按顺序读取...")

    # 3. 堆叠为三维体素（Z×Y×X = 128×128×128），完美支持中文路径读取
    voxel_3d = []
    for idx, file in enumerate(z_slice_files):
        file_path = os.path.join(Z_SLICE_DIR, file)
        # 核心修复：中文路径读取（替代cv2.imread，避免路径编码问题）
        try:
            with open(file_path, 'rb') as f:
                img_data = np.fromfile(f, dtype=np.uint8)
                # 灰度模式读取，保留原始二值化信息（0/255，无失真）
                img = cv2.imdecode(img_data, cv2.IMREAD_GRAYSCALE)
        except Exception as e:
            print(f"❌ 错误：无法读取切片{file}，原因：{str(e)}（检查文件是否损坏/有特殊字符）")
            return

        # 校验2：切片尺寸必须为128×128，与训练/推理严格对齐
        if img is None or img.shape != TARGET_SIZE:
            curr_shape = img.shape if img is not None else "文件损坏/空"
            print(f"❌ 错误：切片{file}尺寸异常！要求128×128，当前为{curr_shape}")
            return

        voxel_3d.append(img)
        # 进度打印（每32张更新一次，更直观，避免刷屏）
        if (idx + 1) % 32 == 0:
            print(f"   已读取{idx+1}/128张Z方向切片")

    # 转换为numpy数组，固定维度128×128×128，保留uint8二值化格式（无精度损失）
    voxel_3d = np.array(voxel_3d, dtype=np.uint8)
    print(f"\n✅ Z方向切片读取完成，已堆叠为三维体素：{voxel_3d.shape}（Z×Y×X）")

    # 4. 原有功能：生成Y方向128张切片（XZ平面，固定Y坐标，提取Z×X）
    print("\n📤 正在生成Y方向切片（XZ平面）...")
    for y_idx in range(128):
        # 核心逻辑：固定Y坐标，提取所有Z的X像素 → 得到128×128的XZ平面
        y_slice = voxel_3d[:, y_idx, :]
        # 命名规则：000.bmp ~ 127.bmp（严格对应Y坐标0~127，与训练SAMPLE_Y匹配）
        y_slice_name = f"{y_idx:03d}.{SLICE_FMT}"
        y_slice_path = os.path.join(Y_SLICE_DIR, y_slice_name)

        # 中文路径保存：避免cv2.imwrite中文乱码/保存失败
        _, img_encode = cv2.imencode(f".{SLICE_FMT}", y_slice)
        img_encode.tofile(y_slice_path)

        # 进度打印
        if (y_idx + 1) % 32 == 0:
            print(f"   已生成{y_idx+1}/128张Y方向切片")
    print(f"✅ Y方向切片生成完成：{Y_SLICE_DIR}")

    # 5. 【新增核心功能】生成X方向128张切片（YZ平面，固定X坐标，提取Z×Y）
    print("\n📤 正在生成X方向切片（YZ平面，三正交所需）...")
    for x_idx in range(128):
        # 核心逻辑：固定X坐标，提取所有Z的Y像素 → 得到128×128的YZ平面（匹配三正交输入的YZ面）
        x_slice = voxel_3d[:, :, x_idx]
        # 命名规则：000.bmp ~ 127.bmp（严格对应X坐标0~127，与训练SAMPLE_X完全匹配）
        x_slice_name = f"{x_idx:03d}.{SLICE_FMT}"
        x_slice_path = os.path.join(X_SLICE_DIR, x_slice_name)

        # 中文路径保存：与Y方向一致，保证二值化无失真
        _, img_encode = cv2.imencode(f".{SLICE_FMT}", x_slice)
        img_encode.tofile(x_slice_path)

        # 进度打印
        if (x_idx + 1) % 32 == 0:
            print(f"   已生成{x_idx+1}/128张X方向切片")
    print(f"✅ X方向切片生成完成：{X_SLICE_DIR}")

    # 6. 生成完成最终提示（清晰标注各方向用途，匹配三正交改造）
    print(f"\n🎉 全部生成完成！三正交输入所需切片已备齐")
    print(f"├─ 📁 Z方向（原始）：{Z_SLICE_DIR} → XY平面切片（训练SAMPLE_Z采样）")
    print(f"├─ 📁 Y方向（生成）：{Y_SLICE_DIR} → XZ平面切片（训练SAMPLE_Y采样）")
    print(f"└─ 📁 X方向（生成）：{X_SLICE_DIR} → YZ平面切片（训练SAMPLE_X采样）")
    print(f"\n📄 命名规则：所有方向均为 000.bmp ~ 127.bmp（严格对应坐标0~127）")
    print(f"🎨 像素特性：保留原始二值化（0/255），无压缩、无失真，可直接挑选稀疏切片用于训练/推理！")

if __name__ == "__main__":
    main()