#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
检查数据路径配置是否正确
"""

import os
import sys
import glob


def check_path_exists(path, name):
    """检查路径是否存在"""
    if os.path.exists(path):
        print(f"✓ {name}: {path}")
        return True
    else:
        print(f"✗ {name} 不存在: {path}")
        return False


def count_files(path, pattern):
    """统计匹配的文件数量"""
    files = glob.glob(os.path.join(path, pattern))
    return len(files)


def main():
    print("=" * 80)
    print("检查 MLC_New_Arch 数据路径配置")
    print("=" * 80 + "\n")

    all_ok = True

    # 1. 检查数据根目录
    print("【1. 数据根目录】")
    data_root = "/disk/disk1/jjt/MLC/fashion"
    if check_path_exists(data_root, "数据根目录（CSV文件所在）"):
        print()
    else:
        all_ok = False
        print("⚠️  请确保数据根目录存在\n")
        return

    # 2. 检查 DC-AE latents 目录
    print("【2. DC-AE Latents 目录】")
    latents_root = "/disk/disk1/jjt/data/dcae_latents"
    if check_path_exists(latents_root, "Latents 根目录"):

        # 检查子目录
        subdirs = [
            "train_texture",
            "test_texture",
            "train_densepose",
            "test_densepose",
            "train_highres",
            "test_highres"
        ]

        for subdir in subdirs:
            subpath = os.path.join(latents_root, subdir)
            if check_path_exists(subpath, f"  ├─ {subdir}"):
                # 统计文件数量
                if "texture" in subdir:
                    count = count_files(subpath, "*.npy")
                    print(f"     └─ 包含 {count} 个 .npy 文件")
                elif "highres" in subdir or "densepose" in subdir:
                    count_jpg = count_files(subpath, "*.jpg")
                    count_png = count_files(subpath, "*.png")
                    if count_jpg > 0:
                        print(f"     └─ 包含 {count_jpg} 个 .jpg 文件")
                    if count_png > 0:
                        print(f"     └─ 包含 {count_png} 个 .png 文件")
            else:
                all_ok = False
        print()
    else:
        all_ok = False
        print("⚠️  Latents 目录不存在\n")

    # 3. 检查 CSV 文件
    print("【3. CSV 配置文件】")
    csv_files = [
        "train.csv",
        "test.csv",
        "fasion-resize-annotation-train.csv",
        "fasion-resize-annotation-test.csv"
    ]

    for csv_file in csv_files:
        csv_path = os.path.join(data_root, csv_file)
        if check_path_exists(csv_path, f"  {csv_file}"):
            # 统计行数
            try:
                with open(csv_path, 'r') as f:
                    lines = len(f.readlines()) - 1  # 减去表头
                print(f"     └─ 包含 {lines} 条数据")
            except:
                pass
        else:
            all_ok = False
    print()

    # 4. 检查预训练模型
    print("【4. 预训练模型】")
    pretrained_models = [
        ("/disk/disk1/jjt/MLC/pretrained_models/control_v11p_sd15_seg/diffusion_pytorch_model.bin", "Pose Guider"),
        ("/disk/disk1/jjt/MLC/pretrained_models/dinov2_vitb14_pretrain.pth", "DinoV2"),
        ("/disk/disk1/jjt/MLC_New_Arch/pretrained_models/faceid_resnet.pth", "Face ID"),
    ]

    for model_path, model_name in pretrained_models:
        check_path_exists(model_path, f"  {model_name}")
    print()

    # 5. 检查配置文件
    print("【5. 配置文件】")
    config_files = [
        "/disk/disk1/jjt/MLC_New_Arch/configs/config.yaml",
        "/disk/disk1/jjt/MLC_New_Arch/configs/config_latents.yaml"
    ]

    for config_file in config_files:
        check_path_exists(config_file, f"  {os.path.basename(config_file)}")
    print()

    # 6. 验证 latents 文件示例
    print("【6. Latents 文件验证】")
    train_latents_dir = os.path.join(latents_root, "train_texture")
    if os.path.exists(train_latents_dir):
        sample_files = glob.glob(os.path.join(train_latents_dir, "*.npy"))[:5]

        if sample_files:
            print(f"  检查前 5 个 latent 文件...")
            import numpy as np

            for i, fpath in enumerate(sample_files, 1):
                try:
                    latent = np.load(fpath)
                    shape = latent.shape
                    dtype = latent.dtype

                    # 检查形状是否正确
                    if shape == (32, 16, 16):
                        status = "✓"
                    else:
                        status = "✗"
                        all_ok = False

                    fname = os.path.basename(fpath)
                    print(f"    {status} {fname}: shape={shape}, dtype={dtype}")
                except Exception as e:
                    print(f"    ✗ {os.path.basename(fpath)}: 加载失败 ({e})")
                    all_ok = False
        else:
            print("  ⚠️  未找到任何 .npy 文件")
            all_ok = False
    print()

    # 总结
    print("=" * 80)
    if all_ok:
        print("✓ 所有路径检查通过！可以开始训练。")
        print("\n下一步:")
        print("  1. 运行: python test_dataset.py")
        print("  2. 根据输出调整 vae_scale_factor")
        print("  3. 运行: python train.py --config configs/config_latents.yaml")
    else:
        print("✗ 部分检查失败，请修复上述问题。")
        print("\n常见问题:")
        print("  - 确保 dcae_latents 目录存在")
        print("  - 确保已经预处理所有图像生成 .npy 文件")
        print("  - 检查 CSV 文件是否在正确位置")
    print("=" * 80)


if __name__ == "__main__":
    main()
