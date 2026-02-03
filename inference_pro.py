import argparse
import os
import torch
import torch.nn.functional as F
import numpy as np
from torchvision.utils import save_image
from tqdm import tqdm
from diffusers.training_utils import EMAModel

# Import project modules
from utils.config_loader import load_config, resolve_all_paths
from models import MainModel
from datasets import PisTestDeepFashionLatents

def get_mask_from_pose(pose_tensor):
    """
    Create a binary mask from DensePose image.
    pose_tensor: (B, 3, H, W)
    Returns: (B, 1, H, W) binary mask (1 for foreground, 0 for background)
    """
    mask = torch.sum(pose_tensor, dim=1, keepdim=True)
    mask = (mask > 0.05).float()
    return mask

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="/disk/disk1/jjt/MLC_DIT/configs/outputs/dc_ae_dit_latents_v1/checkpoint-103", help="Path to checkpoint directory")
    parser.add_argument("--config", type=str, default="configs/config_latents.yaml", help="Path to config file")
    parser.add_argument("--output", type=str, default="inference_results_pro", help="Output directory")
    parser.add_argument("--num_samples", type=int, default=8, help="Number of samples to generate")
    args = parser.parse_args()

    # 0. Setup
    os.makedirs(args.output, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load Config
    cfg = load_config(args.config)
    cfg = resolve_all_paths(cfg, os.path.dirname(os.path.abspath(args.config)))

    # 2. Model Setup
    print("Loading model structure...")
    model = MainModel(cfg, load_autoencoder=True)
    model.to(device)

    # 3. Load Weights (Priority: EMA > Standard)
    ema_path = os.path.join(args.checkpoint, "ema_model.bin")
    std_path = os.path.join(args.checkpoint, "pytorch_model.bin")

    if os.path.exists(ema_path):
        print(f"Loading EMA weights from {ema_path} ...")
        try:
            # Initialize empty EMA model to load state
            ema_model = EMAModel(model.parameters(), model_cls=MainModel, model_config=model.config if hasattr(model, 'config') else None)
            ema_model.to(device)

            # Load state dict
            ema_state_dict = torch.load(ema_path, map_location=device)
            ema_model.load_state_dict(ema_state_dict)

            # Copy shadow params to model
            ema_model.copy_to(model.parameters())
            print("EMA weights loaded and applied to model.")
        except Exception as e:
            print(f"Failed to load EMA: {e}")
            print(f"Falling back to standard weights: {std_path}")
            state_dict = torch.load(std_path, map_location=device)
            model.load_state_dict(state_dict, strict=False)
    elif os.path.exists(std_path):
        print(f"Loading standard weights from {std_path} ...")
        state_dict = torch.load(std_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)
    else:
        print(f"Error: No checkpoint found at {args.checkpoint}")
        return

    model.eval()

    # 4. Dataset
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

    # Indices
    indices = np.random.choice(len(test_dataset), args.num_samples, replace=False)
    print(f"Generating samples for indices: {indices}")

    # 5. Inference Settings
    num_steps = 50
    dt = 1.0 / num_steps

    # Define scales to test: 1.0 (Standard/Noise Offset target), 0.9 (Contrast Fix)
    test_scales = [1.0, 0.9]

    with torch.no_grad():
        for i, idx in enumerate(indices):
            sample = test_dataset[idx]

            # Prepare inputs
            img_src = sample['img_cond_from'].unsqueeze(0).to(device)
            img_dino = sample['img_cond_dinor'].unsqueeze(0).to(device)
            pose_tgt = sample['pose_img_to'].unsqueeze(0).to(device)
            face_emb = torch.from_numpy(sample['face_emb']).unsqueeze(0).to(device)

            # Visualization Helpers
            img_src_viz = sample['img_src'].unsqueeze(0).to(device)
            img_src_viz = img_src_viz * 0.5 + 0.5
            img_tgt_viz = sample['img_tgt'].unsqueeze(0).to(device)
            img_tgt_viz = img_tgt_viz * 0.5 + 0.5

            # Resize Pose for Viz
            pose_viz = F.interpolate(pose_tgt, size=(512, 512), mode='nearest')

            # Generate Mask from Pose (for BG replacement)
            mask_fg = get_mask_from_pose(pose_viz) # (1, 1, 512, 512)

            # --- Generation ---

            # 1. Encode Source for Ref Flow
            img_src_highres = F.interpolate(img_src, size=(1152, 768), mode='bilinear', align_corners=False)
            _, latents_src = model.autoencoder(img_src_highres)
            latents_src = latents_src * cfg.model.vae_scale_factor

            # 2. Get Context
            context, feat_pose = model.get_context(img_src, pose_tgt, imgs_dino=img_dino, face_emb=face_emb)

            # 3. Init Latents (Noise)
            # Size: 36x24
            latents = torch.randn((1, 32, 36, 24), device=device)

            # 4. Sampling Loop
            for step in tqdm(range(num_steps), desc=f"Sample {i+1}/{len(indices)}"):
                t_input = torch.full((1,), step / num_steps, device=device, dtype=torch.float32)

                v_pred = model.forward_dit(latents, feat_pose, latents_src, t_input, context)
                v_pred = v_pred[:, :32, :, :]

                latents = latents + v_pred * dt

            # 5. Decode & Post-process
            results = []

            for s in test_scales:
                # Apply scale
                scaled_z = latents * s
                scaled_z = scaled_z / cfg.model.vae_scale_factor

                # Decode
                img_gen = model.autoencoder.decode(scaled_z)
                img_gen = torch.clamp(img_gen, 0, 1)

                # Resize to 512 for grid
                img_gen_512 = F.interpolate(img_gen, size=(512, 512), mode='bilinear', antialias=True)
                results.append(img_gen_512)

                # If scale is 0.9, also generate a White BG version
                if s == 0.9:
                    white_bg = torch.ones_like(img_gen_512)
                    img_gen_white = img_gen_512 * mask_fg + white_bg * (1 - mask_fg)
                    results.append(img_gen_white)

            # 6. Save Grid
            # Format: Source | Pose | Gen(1.0) | Gen(0.9) | Gen(0.9)+WhiteBG | GT
            row_items = [img_src_viz, pose_viz] + results + [img_tgt_viz]
            row = torch.cat(row_items, dim=3)

            save_path = os.path.join(args.output, f"pro_sample_{idx}.png")
            save_image(row, save_path)
            print(f"Saved: {save_path}")

    print("Inference Complete.")

if __name__ == "__main__":
    main()
