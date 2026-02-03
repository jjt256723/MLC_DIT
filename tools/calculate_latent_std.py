#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
计算 DC-AE Latents 数据集的真实标准差
用于确定正确的 vae_scale_factor
"""

import os
import sys
import glob
import numpy as np
import torch
from tqdm import tqdm
import argparse


def calculate_latent_statistics(latents_root, num_samples=1000, split='train'):
    """
    计算 latents 的统计特性

    Args:
        latents_root: latents 根目录
        num_samples: 采样多少个文件（避免内存爆炸）
        split: 'train' 或 'test'
    """

    print("="*80)
    print("DC-AE Latents 统计分析")
    print("="*80)

    # 1. 查找 latent 文件
    # 尝试多种目录结构
    possible_dirs = [
        os.path.join(latents_root, f'{split}_texture'),  # 标准结构
        os.path.join(latents_root, split),                # 简化结构
        latents_root,                                      # 扁平结构（直接在根目录）
    ]

    latent_dir = None
    for dir_path in possible_dirs:
        if os.path.exists(dir_path):
            test_files = glob.glob(os.path.join(dir_path, '*.npy'))
            if len(test_files) > 0:
                latent_dir = dir_path
                print(f"✓ 找到 latent 目录: {latent_dir}")
                break

    if latent_dir is None:
        print(f"❌ 错误: 在以下位置都没有找到 .npy 文件:")
        for dir_path in possible_dirs:
            print(f"  - {dir_path}")
        return

    # 查找所有 .npy 文件
    latent_files = glob.glob(os.path.join(latent_dir, '**/*.npy'), recursive=True)

    if len(latent_files) == 0:
        print(f"❌ 错误: 在 {latent_dir} 中没有找到 .npy 文件")
        return

    print(f"✓ 找到 {len(latent_files)} 个 latent 文件")

    # 2. 采样（避免加载全部数据）
    if len(latent_files) > num_samples:
        import random
        random.seed(42)
        sampled_files = random.sample(latent_files, num_samples)
        print(f"✓ 随机采样 {num_samples} 个文件进行分析")
    else:
        sampled_files = latent_files
        print(f"✓ 使用全部 {len(sampled_files)} 个文件")

    # 3. 加载并统计
    print("\n正在加载 latents...")

    all_values = []
    latent_shapes = []

    for latent_path in tqdm(sampled_files, desc="加载中"):
        try:
            latent = np.load(latent_path)
            latent_shapes.append(latent.shape)

            # 展平并收集所有数值
            all_values.append(latent.flatten())

        except Exception as e:
            print(f"\n⚠️  加载失败: {latent_path}")
            print(f"   错误: {e}")
            continue

    if len(all_values) == 0:
        print("❌ 错误: 没有成功加载任何 latent 文件")
        return

    # 4. 合并并计算统计量
    print("\n正在计算统计量...")
    all_values = np.concatenate(all_values)

    mean = np.mean(all_values)
    std = np.std(all_values)
    median = np.median(all_values)
    min_val = np.min(all_values)
    max_val = np.max(all_values)

    # 5. 打印结果
    print("\n" + "="*80)
    print("📊 统计结果")
    print("="*80)
    print(f"\n数据集信息:")
    print(f"  采样文件数:     {len(all_values) // np.prod(latent_shapes[0])} 个")
    print(f"  总数值数量:     {len(all_values):,}")
    print(f"  Latent Shape:   {latent_shapes[0]} (C, H, W)")

    print(f"\n数值分布:")
    print(f"  均值 (Mean):    {mean:.6f}")
    print(f"  标准差 (Std):   {std:.6f}")
    print(f"  中位数 (Median): {median:.6f}")
    print(f"  最小值 (Min):   {min_val:.6f}")
    print(f"  最大值 (Max):   {max_val:.6f}")
    print(f"  范围 (Range):   [{min_val:.2f}, {max_val:.2f}]")

    # 6. 计算推荐的 vae_scale_factor
    print("\n" + "="*80)
    print("🎯 推荐的 vae_scale_factor")
    print("="*80)

    recommended_scale = 1.0 / std

    print(f"\n标准公式: vae_scale_factor = 1.0 / std(latents)")
    print(f"\n✨ 推荐值: {recommended_scale:.6f}")
    print(f"   (使用此值可使 latents 标准差归一化到 1.0)")

    # 7. 对比常见值
    print(f"\n参考对比:")
    print(f"  Stable Diffusion:  0.18215")
    print(f"  Sana (DC-AE):      ~0.41")
    print(f"  你的数据集:         {recommended_scale:.6f}")

    if abs(recommended_scale - 0.18215) < 0.05:
        print(f"\n⚠️  注意: 你的值接近 SD，但 DC-AE 通常应该在 0.3-0.5 范围")
    elif abs(recommended_scale - 0.41) < 0.05:
        print(f"\n✓ 你的值接近 Sana 的标准 DC-AE 设置，看起来正常")
    elif recommended_scale < 0.2:
        print(f"\n⚠️  警告: 值偏小，可能导致推理时放大过度 → 对比度过高")
    elif recommended_scale > 0.6:
        print(f"\n⚠️  警告: 值偏大，可能导致训练时压缩过度 → 信息损失")

    # 8. 配置文件更新建议
    print("\n" + "="*80)
    print("📝 配置文件更新建议")
    print("="*80)
    print(f"\n在你的 config_latents_v2.yaml 中设置:")
    print(f"\nmodel:")
    print(f"    vae_scale_factor: {recommended_scale:.6f}")

    # 9. 分位数分析（检测异常值）
    print("\n" + "="*80)
    print("📈 分位数分析 (检测异常值)")
    print("="*80)

    percentiles = [1, 5, 25, 50, 75, 95, 99]
    print("\n  分位数 | 数值")
    print("  -------|----------")
    for p in percentiles:
        val = np.percentile(all_values, p)
        print(f"  {p:3d}%   | {val:8.3f}")

    # 检测极端值
    p99 = np.percentile(all_values, 99)
    p1 = np.percentile(all_values, 1)

    if abs(p99) > 10 or abs(p1) > 10:
        print(f"\n⚠️  警告: 检测到极端值 (>10)，可能存在异常 latent")
        print(f"   这可能导致训练不稳定")

    # 10. 保存结果到文件
    output_file = os.path.join(latents_root, f'latent_statistics_{split}.txt')
    with open(output_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("DC-AE Latents 统计分析结果\n")
        f.write("="*80 + "\n\n")
        f.write(f"采样文件数: {len(all_values) // np.prod(latent_shapes[0])}\n")
        f.write(f"Latent Shape: {latent_shapes[0]}\n\n")
        f.write(f"均值:   {mean:.6f}\n")
        f.write(f"标准差: {std:.6f}\n")
        f.write(f"中位数: {median:.6f}\n")
        f.write(f"最小值: {min_val:.6f}\n")
        f.write(f"最大值: {max_val:.6f}\n\n")
        f.write(f"推荐的 vae_scale_factor: {recommended_scale:.6f}\n")

    print(f"\n✓ 统计结果已保存到: {output_file}")

    print("\n" + "="*80)

    return {
        'mean': mean,
        'std': std,
        'recommended_scale_factor': recommended_scale,
        'shape': latent_shapes[0]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="计算 DC-AE Latents 的统计特性")
    parser.add_argument(
        "--latents_root",
        type=str,
        default="/disk/disk1/jjt/MLC_DIT/data/dcae_latents",
        help="Latents 根目录路径"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=1000,
        help="采样的文件数量（避免内存溢出）"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "test"],
        help="分析 train 还是 test 数据集"
    )

    args = parser.parse_args()

    print(f"\n参数:")
    print(f"  Latents Root: {args.latents_root}")
    print(f"  采样数量: {args.num_samples}")
    print(f"  数据集: {args.split}")
    print()

    calculate_latent_statistics(
        latents_root=args.latents_root,
        num_samples=args.num_samples,
        split=args.split
    )
