#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试预处理 latents 数据集是否正确加载
"""

import os
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader

# 添加项目路径
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from MLC_New_Arch.datasets import PisTrainDeepFashionLatents


def test_dataset_loading():
    """测试数据集基本加载功能"""
    print("=" * 80)
    print("测试数据集加载...")
    print("=" * 80)

    # 配置路径
    data_root = "/disk/disk1/jjt/MLC/fashion"
    latents_root = "/disk/disk1/jjt/data/dcae_latents"

    # 创建数据集
    try:
        dataset = PisTrainDeepFashionLatents(
            data_root=data_root,
            latents_root=latents_root,
            pose_img_size=[512, 512],
            cond_img_size=[256, 256]
        )
        print(f"✓ 数据集创建成功")
        print(f"  数据集大小: {len(dataset)}")
    except Exception as e:
        print(f"✗ 数据集创建失败: {e}")
        return False

    # 测试加载单个样本
    try:
        sample = dataset[0]
        print(f"\n✓ 成功加载第一个样本")
        print(f"  样本包含的键: {list(sample.keys())}")

        # 检查各个字段的形状
        print(f"\n数据形状:")
        for key, value in sample.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key:20s}: {tuple(value.shape)}")
            elif isinstance(value, np.ndarray):
                print(f"  {key:20s}: {value.shape} (numpy)")
    except Exception as e:
        print(f"✗ 加载样本失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    # 验证必要字段
    required_keys = ['latents_tgt', 'img_cond', 'pose_img_tgt', 'img_cond_dinor']
    missing_keys = [k for k in required_keys if k not in sample]
    if missing_keys:
        print(f"\n✗ 缺少必要字段: {missing_keys}")
        return False
    else:
        print(f"\n✓ 所有必要字段都存在")

    # 验证 latents 形状
    expected_latent_shape = (32, 16, 16)
    actual_shape = tuple(sample['latents_tgt'].shape)
    if actual_shape == expected_latent_shape:
        print(f"✓ Latents 形状正确: {actual_shape}")
    else:
        print(f"✗ Latents 形状错误: 期望 {expected_latent_shape}, 实际 {actual_shape}")
        return False

    return True


def test_dataloader():
    """测试 DataLoader 批次加载"""
    print("\n" + "=" * 80)
    print("测试 DataLoader 批次加载...")
    print("=" * 80)

    data_root = "/disk/disk1/jjt/MLC/fashion"
    latents_root = "/disk/disk1/jjt/data/dcae_latents"

    dataset = PisTrainDeepFashionLatents(
        data_root=data_root,
        latents_root=latents_root,
        pose_img_size=[512, 512],
        cond_img_size=[256, 256]
    )

    # 创建 DataLoader
    batch_size = 4
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        drop_last=True
    )

    # 测试加载一个 batch
    try:
        batch = next(iter(dataloader))
        print(f"✓ 成功加载一个 batch")
        print(f"  Batch size: {batch_size}")

        print(f"\nBatch 数据形状:")
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                print(f"  {key:20s}: {tuple(value.shape)}")

        # 验证 batch 维度
        latents_batch = batch['latents_tgt']
        expected_batch_shape = (batch_size, 32, 16, 16)
        if tuple(latents_batch.shape) == expected_batch_shape:
            print(f"\n✓ Batch latents 形状正确: {tuple(latents_batch.shape)}")
        else:
            print(f"\n✗ Batch latents 形状错误: 期望 {expected_batch_shape}, 实际 {tuple(latents_batch.shape)}")
            return False

    except Exception as e:
        print(f"✗ 加载 batch 失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    return True


def analyze_latents_statistics():
    """分析 latents 的统计特性"""
    print("\n" + "=" * 80)
    print("分析 Latents 统计特性...")
    print("=" * 80)

    data_root = "/disk/disk1/jjt/MLC/fashion"
    latents_root = "/disk/disk1/jjt/data/dcae_latents"

    dataset = PisTrainDeepFashionLatents(
        data_root=data_root,
        latents_root=latents_root,
        pose_img_size=[512, 512],
        cond_img_size=[256, 256]
    )

    # 采样一些样本计算统计量
    num_samples = min(100, len(dataset))
    print(f"分析前 {num_samples} 个样本...")

    latents_list = []
    for i in range(num_samples):
        try:
            sample = dataset[i]
            latents_list.append(sample['latents_tgt'].numpy())
        except Exception as e:
            print(f"警告: 跳过样本 {i}, 错误: {e}")
            continue

    if not latents_list:
        print("✗ 没有成功加载任何样本")
        return False

    latents_array = np.stack(latents_list)

    print(f"\nLatents 统计信息 (基于 {len(latents_list)} 个样本):")
    print(f"  形状: {latents_array.shape}")
    print(f"  均值: {latents_array.mean():.6f}")
    print(f"  标准差: {latents_array.std():.6f}")
    print(f"  最小值: {latents_array.min():.6f}")
    print(f"  最大值: {latents_array.max():.6f}")

    # 建议的 scale factor
    suggested_scale = 1.0 / latents_array.std()
    print(f"\n建议的 vae_scale_factor: {suggested_scale:.6f}")
    print(f"  (使用此值可使 latents 标准差接近 1.0)")

    return True


def check_missing_files():
    """检查是否有缺失的 latent 文件"""
    print("\n" + "=" * 80)
    print("检查缺失的 latent 文件...")
    print("=" * 80)

    data_root = "/disk/disk1/jjt/MLC/fashion"
    latents_root = "/disk/disk1/jjt/data/dcae_latents"

    dataset = PisTrainDeepFashionLatents(
        data_root=data_root,
        latents_root=latents_root,
        pose_img_size=[512, 512],
        cond_img_size=[256, 256]
    )

    num_check = min(1000, len(dataset))
    missing_count = 0
    missing_files = []

    print(f"检查前 {num_check} 个样本...")
    for i in range(num_check):
        img_name_from, img_name_to = dataset.img_items[i]
        latent_path = dataset.get_latent_path(img_name_to)

        if not os.path.exists(latent_path):
            missing_count += 1
            missing_files.append(latent_path)
            if missing_count <= 5:  # 只打印前5个
                print(f"  缺失: {latent_path}")

    if missing_count > 0:
        print(f"\n✗ 发现 {missing_count}/{num_check} 个文件缺失")
        if missing_count > 5:
            print(f"  (仅显示前 5 个，总共 {missing_count} 个)")
        return False
    else:
        print(f"\n✓ 所有检查的文件都存在")
        return True


def main():
    """主测试函数"""
    print("\n" + "=" * 80)
    print("DC-AE Latents 数据集测试")
    print("=" * 80 + "\n")

    all_passed = True

    # 测试1: 基本加载
    if not test_dataset_loading():
        all_passed = False
        print("\n⚠️  基本加载测试失败，跳过后续测试")
        return

    # 测试2: DataLoader
    if not test_dataloader():
        all_passed = False

    # 测试3: 统计分析
    if not analyze_latents_statistics():
        all_passed = False

    # 测试4: 检查缺失文件
    if not check_missing_files():
        all_passed = False

    # 总结
    print("\n" + "=" * 80)
    if all_passed:
        print("✓ 所有测试通过！数据集配置正确。")
    else:
        print("✗ 部分测试失败，请检查上述错误信息。")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
