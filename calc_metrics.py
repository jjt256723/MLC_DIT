import argparse
import os
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import lpips
from torchmetrics.image import StructuralSimilarityIndexMeasure, PeakSignalNoiseRatio

# Import project modules
from utils.config_loader import load_config, resolve_all_paths
from models import MainModel
from datasets import PisTestDeepFashionLatents

def main():
    # 0. Configuration
    checkpoint_path = "/disk/disk1/jjt/MLC_DIT/configs/outputs/dc_ae_dit_latents_v1/checkpoint-99/pytorch_model.bin"
    config_path = "configs/config_latents.yaml"
    num_samples = 100 # Number of samples to evaluate (set to None for full dataset)
    batch_size = 1 # Keep it 1 for simplicity in inference loop
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")
    print(f"Checkpoint: {checkpoint_path}")

    # 1. Load Config
    cfg = load_config(config_path)
    cfg = resolve_all_paths(cfg, os.path.dirname(os.path.abspath(config_path)))

    # 2. Load Model
    print("Loading model...")
    model = MainModel(cfg, load_autoencoder=True)

    if os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(state_dict, strict=False)
        print("Model weights loaded.")
    else:
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return

    model.to(device)
    model.eval()

    # 3. Load Dataset
    print("Loading test dataset...")
    data_root = cfg.paths.data_root
    latents_root = cfg.paths.dcae_latents_root
    img_size = cfg.model.image_size
    if isinstance(img_size, int): img_size = [img_size, img_size]

    test_dataset = PisTestDeepFashionLatents(
        data_root=data_root,
        latents_root=latents_root,
        pose_img_size=img_size,
        cond_img_size=[256, 256],
        test_img_size=img_size
    )

    # Indices to process
    total_len = len(test_dataset)
    if num_samples is None or num_samples > total_len:
        indices = range(total_len)
    else:
        # Use fixed random seed for reproducibility if random, or just first N
        indices = range(num_samples)

    print(f"Evaluating on {len(indices)} samples...")

    # 4. Initialize Metrics
    # LPIPS (VGG)
    loss_fn_alex = lpips.LPIPS(net='alex').to(device)
    loss_fn_vgg = lpips.LPIPS(net='vgg').to(device)

    # SSIM & PSNR
    calc_ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    calc_psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)

    # Accumulators
    metrics = {
        "ssim": [],
        "psnr": [],
        "lpips_alex": [],
        "lpips_vgg": []
    }

    # 5. Evaluation Loop
    num_steps = 50
    dt = 1.0 / num_steps
    latent_scale_adjustment = 0.9 # Best visual result

    with torch.no_grad():
        for i in tqdm(indices):
            sample = test_dataset[i]

            # Prepare Inputs
            # img_src (Condition): (1, 3, H, W)
            # img_gt (Target): (1, 3, H, W) - Ground Truth
            # Note: PisTestDeepFashionLatents returns img_gt as tensor,
            # usually normalized or in [0,1]. Let's check usage.
            # transform_test is ToTensor(), so it is [0,1].

            img_src = sample['img_cond_from'].unsqueeze(0).to(device)
            img_dino = sample['img_cond_dinor'].unsqueeze(0).to(device)
            pose_tgt = sample['pose_img_to'].unsqueeze(0).to(device)
            face_emb = torch.from_numpy(sample['face_emb']).unsqueeze(0).to(device)
            img_gt = sample['img_gt'].unsqueeze(0).to(device) # High-res GT [0, 1]
            mask = sample['mask'].unsqueeze(0).to(device) # Mask for background replacement

            # Prepare Reference Latents
            # Resize source to model input size and encode
            img_src_highres = F.interpolate(img_src, size=(1152, 768), mode='bilinear', align_corners=False)
            _, latents_src = model.autoencoder(img_src_highres)
            latents_src = latents_src * cfg.model.vae_scale_factor

            # Get Context
            context, feat_pose = model.get_context(img_src, pose_tgt, imgs_dino=img_dino, face_emb=face_emb)

            # Init Latents
            latent_h, latent_w = 36, 24
            latents = torch.randn((1, 32, latent_h, latent_w), device=device)

            # Sampling (Euler)
            for step in range(num_steps):
                t_curr = step / num_steps
                t_tensor = torch.full((1,), t_curr, device=device, dtype=torch.float32)

                v_pred = model.forward_dit(latents, feat_pose, latents_src, t_tensor, context)
                v_pred = v_pred[:, :32, :, :]

                latents = latents + v_pred * dt

            # Decode with Scale Adjustment
            # Adjust scale to fix contrast
            scaled_latents = latents * latent_scale_adjustment
            scaled_latents = scaled_latents / cfg.model.vae_scale_factor

            img_gen = model.autoencoder.decode(scaled_latents)
            img_gen = torch.clamp(img_gen, 0, 1)

            # Resize to match GT if necessary (though both should be 1152x768 or close)
            # To save time and memory for metrics, we can resize both to 512x512
            # Standard practice is often 256 or 512 for LPIPS/FID
            metric_size = (512, 512)

            gen_resized = F.interpolate(img_gen, size=metric_size, mode='bilinear', antialias=True)
            gt_resized = F.interpolate(img_gt, size=metric_size, mode='bilinear', antialias=True)
            mask_resized = F.interpolate(mask, size=metric_size, mode='nearest')

            # Background Replacement: Use GT background for metrics
            # This ensures metrics reflect foreground quality without background noise penalty
            gen_resized = gen_resized * mask_resized + gt_resized * (1 - mask_resized)

            # Calculate Metrics
            # SSIM
            ssim_val = calc_ssim(gen_resized, gt_resized)
            metrics["ssim"].append(ssim_val.item())

            # PSNR
            psnr_val = calc_psnr(gen_resized, gt_resized)
            metrics["psnr"].append(psnr_val.item())

            # LPIPS (Expects input in range [-1, 1])
            # Our images are [0, 1], so normalize to [-1, 1]
            gen_norm = gen_resized * 2.0 - 1.0
            gt_norm = gt_resized * 2.0 - 1.0

            lpips_a = loss_fn_alex(gen_norm, gt_norm)
            metrics["lpips_alex"].append(lpips_a.item())

            lpips_v = loss_fn_vgg(gen_norm, gt_norm)
            metrics["lpips_vgg"].append(lpips_v.item())

    # 6. Report
    print("\n" + "="*30)
    print(f"RESULTS (N={len(indices)})")
    print("="*30)
    print(f"SSIM:       {np.mean(metrics['ssim']):.4f} +/- {np.std(metrics['ssim']):.4f}")
    print(f"PSNR:       {np.mean(metrics['psnr']):.4f} +/- {np.std(metrics['psnr']):.4f}")
    print(f"LPIPS (Alex): {np.mean(metrics['lpips_alex']):.4f} +/- {np.std(metrics['lpips_alex']):.4f}")
    print(f"LPIPS (VGG):  {np.mean(metrics['lpips_vgg']):.4f} +/- {np.std(metrics['lpips_vgg']):.4f}")
    print("="*30)

if __name__ == "__main__":
    main()
