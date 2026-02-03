import argparse
import os
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision.utils import save_image
from tqdm import tqdm

# Import project modules
from utils.config_loader import load_config, resolve_all_paths
from models import MainModel
from datasets import PisTestDeepFashionLatents

def get_mask_from_pose(pose_tensor):
    """
    Create a binary mask from DensePose image.
    pose_tensor: (B, 3, H, W) in range [0, 1] or similar
    Returns: (B, 1, H, W) binary mask (1 for foreground, 0 for background)
    """
    # Sum across channels. If pixel is black (0,0,0), sum is 0.
    # We add a small threshold to avoid noise.
    mask = torch.sum(pose_tensor, dim=1, keepdim=True)
    mask = (mask > 0.05).float()
    return mask

def reinhard_color_transfer(target_tensor, source_tensor, target_mask, source_mask):
    """
    Apply Reinhard color transfer from Source to Target, restricted by masks.
    target_tensor: (1, 3, H, W) - The generated image (to be modified)
    source_tensor: (1, 3, H, W) - The reference image
    masks: (1, 1, H, W) - 1.0 for ROI, 0.0 for ignore
    """
    # Convert to LAB color space could be better, but RGB simple mean/std shift works surprisingly well for brightness/contrast fix.
    # Let's stick to RGB statistics for simplicity and speed in PyTorch.

    # We process each channel independently
    res = target_tensor.clone()

    for c in range(3):
        t_chan = target_tensor[:, c, :, :]
        s_chan = source_tensor[:, c, :, :]

        t_mask = target_mask[:, 0, :, :].bool()
        s_mask = source_mask[:, 0, :, :].bool()

        if t_mask.sum() == 0 or s_mask.sum() == 0:
            continue

        # Get pixels
        t_pixels = t_chan[t_mask]
        s_pixels = s_chan[s_mask]

        # Calculate stats
        t_mean, t_std = t_pixels.mean(), t_pixels.std()
        s_mean, s_std = s_pixels.mean(), s_pixels.std()

        # Apply transfer: (x - mu_t) * (sigma_s / sigma_t) + mu_s
        # Add epsilon to std to avoid division by zero
        eps = 1e-6
        t_chan[t_mask] = (t_chan[t_mask] - t_mean) * (s_std / (t_std + eps)) + s_mean

        # Clamp to valid range
        res[:, c, :, :] = torch.clamp(t_chan, 0, 1)

    return res

def main():
    # 0. Setup
    checkpoint_path = "/disk/disk1/jjt/MLC_DIT/configs/outputs/dc_ae_dit_latents_v1/checkpoint-99/pytorch_model.bin"
    config_path = "configs/config_latents.yaml"
    output_dir = "eval_results_refined"
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load Config
    cfg = load_config(config_path)
    cfg = resolve_all_paths(cfg, os.path.dirname(os.path.abspath(config_path)))

    # 2. Model Setup
    print("Loading model...")
    model = MainModel(cfg, load_autoencoder=True)

    if os.path.exists(checkpoint_path):
        print(f"Loading weights from {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(state_dict, strict=False)
    else:
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return

    model.to(device)
    model.eval()

    # 3. Dataset (Test)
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

    # Pick a few random samples
    indices = np.random.choice(len(test_dataset), 4, replace=False)
    print(f"Generating samples for indices: {indices}")

    # 4. Inference Loop
    num_steps = 50
    dt = 1.0 / num_steps
    latent_scale = 0.9 # Pre-calibration

    with torch.no_grad():
        for i, idx in enumerate(indices):
            sample = test_dataset[idx]

            # Prepare inputs
            img_src = sample['img_cond_from'].unsqueeze(0).to(device)
            img_dino = sample['img_cond_dinor'].unsqueeze(0).to(device)
            pose_tgt = sample['pose_img_to'].unsqueeze(0).to(device)
            pose_src = sample['pose_img_from'].unsqueeze(0).to(device) # Needed for source mask
            face_emb = torch.from_numpy(sample['face_emb']).unsqueeze(0).to(device)

            # Visualization inputs
            img_src_viz = sample['img_src'].unsqueeze(0).to(device)
            img_src_viz = img_src_viz * 0.5 + 0.5 # Un-normalize [-1,1] -> [0,1]
            img_tgt_viz = sample['img_tgt'].unsqueeze(0).to(device)
            img_tgt_viz = img_tgt_viz * 0.5 + 0.5

            # Resize Poses for Viz/Masking (to 512x512)
            pose_tgt_viz = F.interpolate(pose_tgt, size=(512, 512), mode='nearest')
            pose_src_viz = F.interpolate(pose_src, size=(512, 512), mode='nearest')

            # --- Inference ---
            # Encode Source for Ref Flow
            img_src_highres = F.interpolate(img_src, size=(1152, 768), mode='bilinear', align_corners=False)
            _, latents_src = model.autoencoder(img_src_highres)
            latents_src = latents_src * cfg.model.vae_scale_factor

            # Get Context
            context, feat_pose = model.get_context(img_src, pose_tgt, imgs_dino=img_dino, face_emb=face_emb)

            # Init Latents
            latents = torch.randn((1, 32, 36, 24), device=device)

            # Sampling
            for step in tqdm(range(num_steps), desc=f"Sample {i+1}"):
                t_input = torch.full((1,), step / num_steps, device=device, dtype=torch.float32)
                v_pred = model.forward_dit(latents, feat_pose, latents_src, t_input, context)
                v_pred = v_pred[:, :32, :, :]
                latents = latents + v_pred * dt

            # Decode (with scale 0.9)
            latents_decoded = latents * latent_scale
            latents_decoded = latents_decoded / cfg.model.vae_scale_factor
            img_gen = model.autoencoder.decode(latents_decoded)
            img_gen = torch.clamp(img_gen, 0, 1)

            # Resize Gen to 512x512 for refinement
            img_gen_resized = F.interpolate(img_gen, size=(512, 512), mode='bilinear', antialias=True)

            # --- Refinement ---

            # 1. Create Masks
            # Gen mask comes from Target Pose
            mask_gen = get_mask_from_pose(pose_tgt_viz)
            # Src mask comes from Source Pose
            mask_src = get_mask_from_pose(pose_src_viz)

            # 2. Background Replacement
            # Create white background
            white_bg = torch.ones_like(img_gen_resized)
            # Composite: Foreground + White Background
            img_gen_bg_fixed = img_gen_resized * mask_gen + white_bg * (1 - mask_gen)

            # 3. Color Correction (Reinhard on Foreground)
            # Transfer stats from img_src_viz(masked) to img_gen_resized(masked)
            img_gen_color_corrected = reinhard_color_transfer(
                img_gen_resized,
                img_src_viz,
                mask_gen,
                mask_src
            )
            # Re-apply background replacement on the color corrected version
            img_gen_final = img_gen_color_corrected * mask_gen + white_bg * (1 - mask_gen)

            # --- Save ---
            # Grid: Source | Mask_Src | Pose_Tgt | Gen(Raw) | Gen(Refined) | GT
            # Expand masks to 3 channels for viz
            mask_src_viz = mask_src.repeat(1, 3, 1, 1)

            row = torch.cat([
                img_src_viz,
                mask_src_viz, # Visualize mask to debug
                pose_tgt_viz,
                img_gen_resized, # Raw output (just resized)
                img_gen_final,   # Refined (Color + BG)
                img_tgt_viz      # Ground Truth
            ], dim=3)

            save_path = os.path.join(output_dir, f"refine_sample_{idx}.png")
            save_image(row, save_path)
            print(f"Saved refined result to {save_path}")

    print("Refinement complete.")

if __name__ == "__main__":
    main()
