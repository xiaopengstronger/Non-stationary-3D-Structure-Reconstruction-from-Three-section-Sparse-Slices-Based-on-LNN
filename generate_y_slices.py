import os
import cv2
import numpy as np

# ===================== 你的原始路径配置（完全不用改！）=====================
Z_SLICE_DIR = "./Z方向/"    # 你的Z方向切片文件夹（中文名称）
Y_SLICE_DIR = "./Y方向/"    # 自动生成的Y方向切片文件夹（中文名称）
TARGET_SIZE = (128, 128)   # 固定切片尺寸128×128
SLICE_FMT = "bmp"          # 输出格式保持bmp，二值化无失真

def main():
    # 1. 自动创建Y方向输出文件夹
    os.makedirs(Y_SLICE_DIR, exist_ok=True)
    print(f"✅ 输出目录已创建/存在：{Y_SLICE_DIR}")

    # 2. 按数字顺序读取Z方向切片（000.bmp → 127.bmp），过滤非bmp文件
    print("📥 正在读取Z方向切片...")
    try:
        z_slice_files = sorted(
            [f for f in os.listdir(Z_SLICE_DIR) if f.lower().endswith(f".{SLICE_FMT}")],
            key=lambda x: int(os.path.splitext(x)[0])  # 按文件名纯数字排序（000→127）
        )
    except FileNotFoundError:
        print(f"❌ 错误：未找到Z方向文件夹！请确认路径{Z_SLICE_DIR}存在，文件夹名是「Z方向」（不是z方向）")
        return

    # 校验1：必须有128张切片，避免少/多片
    if len(z_slice_files) != 128:
        print(f"❌ 错误：Z方向文件夹需有128张切片，当前仅找到{len(z_slice_files)}张！")
        return
    print(f"   检测到{len(z_slice_files)}张Z方向切片，开始按顺序读取...")

    # 3. 堆叠为三维体素（Z×Y×X = 128×128×128），修复中文路径读取
    voxel_3d = []
    for idx, file in enumerate(z_slice_files):
        file_path = os.path.join(Z_SLICE_DIR, file)
        # ✅ 核心修复：支持中文路径的图片读取（替代cv2.imread）
        try:
            with open(file_path, 'rb') as f:
                img_data = np.fromfile(f, dtype=np.uint8)
                img = cv2.imdecode(img_data, cv2.IMREAD_GRAYSCALE)  # 灰度模式保留二值化（0/255）
        except:
            print(f"❌ 错误：无法读取切片{file}，请检查文件是否损坏、路径是否有特殊字符")
            return

        # 校验2：切片尺寸必须是128×128
        if img is None or img.shape != TARGET_SIZE:
            print(f"❌ 错误：切片{file}异常！尺寸需128×128，当前为{img.shape if img else '文件损坏'}")
            return

        voxel_3d.append(img)
        # 打印进度（每32张更新一次，更直观）
        if (idx+1) % 32 == 0:
            print(f"   已读取{idx+1}/128张Z方向切片")

    # 转换为numpy数组，固定维度128×128×128，保留uint8二值化格式
    voxel_3d = np.array(voxel_3d, dtype=np.uint8)
    print(f"✅ Z方向切片读取完成，已堆叠为三维体素：{voxel_3d.shape}（Z×Y×X）")

    # 4. 生成Y方向128张切片（X-Z平面），支持中文路径保存
    print("\n📤 正在生成Y方向切片...")
    for y_idx in range(128):
        # 核心逻辑：固定Y坐标，提取所有Z的X像素 → 128×128（Z×X）标准X-Z平面
        y_slice = voxel_3d[:, y_idx, :]
        # 命名规则：000.bmp ~ 127.bmp（对应Y坐标0~127）
        y_slice_name = f"{y_idx:03d}.{SLICE_FMT}"
        y_slice_path = os.path.join(Y_SLICE_DIR, y_slice_name)

        # ✅ 核心修复：支持中文路径的图片保存（替代cv2.imwrite）
        _, img_encode = cv2.imencode(f".{SLICE_FMT}", y_slice)
        img_encode.tofile(y_slice_path)

        # 打印进度
        if (y_idx+1) % 32 == 0:
            print(f"   已生成{y_idx+1}/128张Y方向切片")

    # 5. 生成完成最终提示
    print(f"\n🎉 全部生成完成！")
    print(f"📁 Y方向切片保存路径：{Y_SLICE_DIR}")
    print(f"📄 命名规则：000.bmp ~ 127.bmp（严格对应Y坐标0~127）")
    print(f"🎨 像素保留：原始二值化（0/255）无压缩、无失真，可直接用于挑选稀疏切片！")

if __name__ == "__main__":
    main()