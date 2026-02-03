#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试不同 vae_scale_factor 对推理效果的影响
用于诊断色差问题
"""

import argparse
import os
import torch
import torch.nn.functional as F
import numpy as np
from torchvision.utils import save_image
from tqdm import tqdm

# Import project modules
from utils.config_loader import load_config, resolve_all_paths
from models import MainModel
from datasets import PisTestDeepFashionLatents


def get_mask_from_pose(pose_tensor, threshold=0.05):
    """Create binary mask from DensePose"""
    mask = torch.sum(pose_tensor, dim=1, keepdim=True)
    mask = (mask > threshold).float()
    kernel_size = 5
    padding = kernel_size // 2
    mask = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=padding)
    return mask


def main():
    parser = argparse.ArgumentParser(description="测试不同 vae_scale_factor 的效果")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint 路径")
    parser.add_argument("--config", type=str, default="configs/config_latents_v2.yaml", help="配置文件")
    parser.add_argument("--output", type=str, default="test_scales", help="输出目录")
    parser.add_argument("--num_samples", type=int, default=2, help="测试样本数量")
    parser.add_argument("--num_steps", type=int, default=50, help="采样步数")
    args = parser.parse_args()

    # Setup
    os.makedirs(args.output, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("="*80)
    print("测试不同 VAE Scale Factor 的效果")
    print("="*80)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {device}")

    # Load config
    cfg = load_config(args.config)
    cfg = resolve_all_paths(cfg, os.path.dirname(os.path.abspath(args.config)))
    original_scale = cfg.model.get('vae_scale_factor', 1.0)
    print(f"原始配置的 vae_scale_factor: {original_scale}")

    # Test different scale factors
    test_scales = [0.5, 0.7, 0.8, 0.9, 1.0, 1.2]
    print(f"\n将测试以下 scale factors: {test_scales}\n")

    # Load model
    print("加载模型...")
    model = MainModel(cfg, load_autoencoder=True)
    model.to(device)
    model.eval()

    # Load weights
    std_path = os.path.join(args.checkpoint, "pytorch_model.bin")
    ema_path = os.path.join(args.checkpoint, "ema_model.bin")

    if os.path.exists(ema_path):
        print(f"加载 EMA 权重: {ema_path}")
        from diffusers.training_utils import EMAModel
        try:
            ema_model = EMAModel(model.parameters(), model_cls=MainModel)
            ema_model.to(device)
            ema_state_dict = torch.load(ema_path, map_location=device)
            ema_model.load_state_dict(ema_state_dict)
            ema_model.copy_to(model.parameters())
            del ema_model, ema_state_dict
        except:
            state_dict = torch.load(std_path, map_location=device)
            model.load_state_dict(state_dict, strict=False)
            del state_dict
    else:
        print(f"加载标准权重: {std_path}")
        state_dict = torch.load(std_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)
        del state_dict

    torch.cuda.empty_cache()

    # Load dataset
    print("加载测试数据集...")
    data_root = cfg.paths.data_root
    latents_root = cfg.paths.dcae_latents_root
    img_size = cfg.model.image_size
    if isinstance(img_size, int):
        img_size = [img_size, img_size]

    test_dataset = PisTestDeepFashionLatents(
        data_root=data_root,
        latents_root=latents_root,
        pose_img_size=img_size,
        cond_img_size=[256, 256],
        test_img_size=img_size
    )

    # Select samples
    indices = np.random.choice(len(test_dataset), args.num_samples, replace=False)
    print(f"选择的测试样本: {indices}\n")

    # Inference settings
    num_steps = args.num_steps
    dt = 1.0 / num_steps

    # Process each sample
    with torch.no_grad():
        for sample_idx, idx in enumerate(indices):
            print(f"\n{'='*80}")
            print(f"处理样本 {sample_idx+1}/{args.num_samples} (Dataset Index: {idx})")
            print(f"{'='*80}\n")

            # Load sample
            sample = test_dataset[idx]
            img_src = sample['img_cond_from'].unsqueeze(0).to(device)
            img_dino = sample['img_cond_dinor'].unsqueeze(0).to(device)
            pose_tgt = sample['pose_img_to'].unsqueeze(0).to(device)
            face_emb = torch.from_numpy(sample['face_emb']).unsqueeze(0).to(device)

            # Visualization
            img_src_viz = (sample['img_src'].unsqueeze(0) * 0.5 + 0.5).to(device)
            img_tgt_viz = (sample['img_tgt'].unsqueeze(0) * 0.5 + 0.5).to(device)
            pose_viz = F.interpolate(pose_tgt, size=(512, 512), mode='nearest')
            mask_fg = get_mask_from_pose(pose_viz)

            # Encode source
            print("编码源图像...")
            img_src_highres = F.interpolate(img_src, size=(1152, 768), mode='bilinear', align_corners=False)
            _, latents_src_raw = model.autoencoder(img_src_highres)
            del img_src_highres

            # Get context
            print("获取上下文特征...")
            context, feat_pose = model.get_context(img_src, pose_tgt, imgs_dino=img_dino, face_emb=face_emb)
            del img_src, img_dino, face_emb, pose_tgt

            # Test each scale factor
            results = []

            for scale_factor in test_scales:
                print(f"\n测试 scale_factor = {scale_factor}")

                # Scale source latents
                latents_src = latents_src_raw * scale_factor

                # Initialize noise
                latents = torch.randn((1, 32, 36, 24), device=device)

                # Sampling loop
                for step in tqdm(range(num_steps), desc=f"  采样 (scale={scale_factor})", leave=False):
                    t_input = torch.full((1,), step / num_steps, device=device, dtype=torch.float32)
                    v_pred = model.forward_dit(latents, feat_pose, latents_src, t_input, context)
                    v_pred = v_pred[:, :32, :, :]
                    latents = latents + v_pred * dt
                    del v_pred, t_input

                # Decode
                scaled_latents = latents / scale_factor
                img_gen = model.autoencoder.decode(scaled_latents)
                img_gen = torch.clamp(img_gen, 0, 1)
                del latents, scaled_latents

                # Resize and apply mask
                img_gen_512 = F.interpolate(img_gen, size=(512, 512), mode='bilinear', antialias=True)
                white_bg = torch.ones_like(img_gen_512)
                img_gen_final = img_gen_512 * mask_fg + white_bg * (1 - mask_fg)

                results.append((scale_factor, img_gen_final.cpu()))

                del img_gen, img_gen_512, white_bg, img_gen_final
                torch.cuda.empty_cache()

            # Clean up
            del context, feat_pose, latents_src_raw
            torch.cuda.empty_cache()

            # Save comparison grid
            print(f"\n保存对比结果...")

            # Resize visualizations
            img_src_viz_512 = F.interpolate(img_src_viz, size=(512, 512), mode='bilinear', antialias=True)
            img_tgt_viz_512 = F.interpolate(img_tgt_viz, size=(512, 512), mode='bilinear', antialias=True)

            # Create grid rows
            # Row 1: Source | Pose | GT
            row1 = torch.cat([img_src_viz_512.cpu(), pose_viz.cpu(), img_tgt_viz_512.cpu()], dim=3)

            # Row 2-N: Different scale factors (3 per row)
            all_results = [img_src_viz_512.cpu(), pose_viz.cpu(), img_tgt_viz_512.cpu()]  # First row

            for scale_factor, img_gen in results:
                all_results.append(img_gen)

            # Create multi-row grid
            # Row 1: Source | Pose | GT
            # Row 2: scale=0.5 | scale=0.7 | scale=0.8
            # Row 3: scale=0.9 | scale=1.0 | scale=1.2

            row2 = torch.cat([results[0][1], results[1][1], results[2][1]], dim=3)
            row3 = torch.cat([results[3][1], results[4][1], results[5][1]], dim=3)

            full_grid = torch.cat([row1, row2, row3], dim=2)

            # Save
            save_path = os.path.join(args.output, f"sample_{idx}_scale_comparison.png")
            save_image(full_grid, save_path)
            print(f"✓ 保存对比图: {save_path}")

            # Save individual images with labels
            for scale_factor, img_gen in results:
                save_image(img_gen, os.path.join(args.output, f"sample_{idx}_scale_{scale_factor:.1f}.png"))

            # Clean up
            del img_src_viz, img_tgt_viz, img_src_viz_512, img_tgt_viz_512, pose_viz, mask_fg
            del results, all_results, row1, row2, row3, full_grid
            torch.cuda.empty_cache()

    print("\n" + "="*80)
    print("✅ 测试完成！")
    print(f"结果保存在: {args.output}")
    print("="*80)
    print("\n对比图说明:")
    print("  第1行: 源图像 | 姿态 | 真值")
    print("  第2行: scale=0.5 | scale=0.7 | scale=0.8")
    print("  第3行: scale=0.9 | scale=1.0 | scale=1.2")
    print("\n请观察哪个 scale factor 的颜色/对比度最接近真值！")


if __name__ == "__main__":
    main()
