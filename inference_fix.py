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

def get_mask_from_pose(pose_tensor, threshold=0.05):
    """
    Create a binary mask from DensePose image.
    pose_tensor: (B, 3, H, W)
    Returns: (B, 1, H, W) binary mask (1 for foreground, 0 for background)
    """
    mask = torch.sum(pose_tensor, dim=1, keepdim=True)
    mask = (mask > threshold).float()

    # Optional: Apply morphological operations to smooth mask
    # Simple dilation to avoid edge artifacts
    kernel_size = 5
    padding = kernel_size // 2
    mask = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=padding)

    return mask

def adjust_brightness_contrast(image, brightness=0.0, contrast=1.0):
    """
    Adjust brightness and contrast of image tensor.
    image: (B, C, H, W) in range [0, 1]
    brightness: shift in range [-1, 1]
    contrast: scale factor (1.0 = no change, <1.0 = reduce contrast, >1.0 = increase)
    """
    # Contrast adjustment: (img - 0.5) * contrast + 0.5
    adjusted = (image - 0.5) * contrast + 0.5 + brightness
    return torch.clamp(adjusted, 0, 1)

def color_match_histogram(generated, reference, mask=None):
    """
    Match color distribution of generated image to reference.
    Simple mean/std matching per channel.
    """
    if mask is not None:
        # Only match colors in foreground region
        mask_expanded = mask.expand_as(generated)
        gen_masked = generated * mask_expanded
        ref_masked = reference * mask_expanded

        # Calculate stats only on non-zero pixels
        mean_gen = gen_masked.sum(dim=(2, 3)) / (mask_expanded.sum(dim=(2, 3)) + 1e-6)
        mean_ref = ref_masked.sum(dim=(2, 3)) / (mask_expanded.sum(dim=(2, 3)) + 1e-6)

        std_gen = torch.sqrt(((gen_masked - mean_gen[..., None, None]) ** 2).sum(dim=(2, 3)) / (mask_expanded.sum(dim=(2, 3)) + 1e-6))
        std_ref = torch.sqrt(((ref_masked - mean_ref[..., None, None]) ** 2).sum(dim=(2, 3)) / (mask_expanded.sum(dim=(2, 3)) + 1e-6))
    else:
        mean_gen = generated.mean(dim=(2, 3), keepdim=True)
        mean_ref = reference.mean(dim=(2, 3), keepdim=True)
        std_gen = generated.std(dim=(2, 3), keepdim=True)
        std_ref = reference.std(dim=(2, 3), keepdim=True)

    # Normalize and scale
    matched = (generated - mean_gen[..., None, None]) / (std_gen[..., None, None] + 1e-6)
    matched = matched * std_ref[..., None, None] + mean_ref[..., None, None]

    return torch.clamp(matched, 0, 1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="/disk/disk1/jjt/MLC_DIT/configs/outputs/dc_ae_dit_latents_v1/checkpoint-103", help="Path to checkpoint directory")
    parser.add_argument("--config", type=str, default="configs/config_latents.yaml", help="Path to config file")
    parser.add_argument("--output", type=str, default="inference_results_fixed", help="Output directory")
    parser.add_argument("--num_samples", type=int, default=8, help="Number of samples to generate")

    # Color correction options
    parser.add_argument("--contrast_scale", type=float, default=0.85, help="Contrast reduction (0.8-1.0, lower = less contrast)")
    parser.add_argument("--brightness_adjust", type=float, default=0.05, help="Brightness adjustment (-0.2 to 0.2)")
    parser.add_argument("--latent_scale", type=float, default=0.92, help="Latent scaling before decode (0.85-0.95)")
    parser.add_argument("--color_match", action="store_true", help="Apply color matching to reference")
    parser.add_argument("--white_bg", action="store_true", help="Replace background with white")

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
    print(f"\nSettings:")
    print(f"  Contrast Scale: {args.contrast_scale}")
    print(f"  Brightness Adjust: {args.brightness_adjust}")
    print(f"  Latent Scale: {args.latent_scale}")
    print(f"  Color Matching: {args.color_match}")
    print(f"  White Background: {args.white_bg}\n")

    # 5. Inference Settings
    num_steps = 50
    dt = 1.0 / num_steps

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
            mask_fg = get_mask_from_pose(pose_viz, threshold=0.05)

            # --- Generation ---
            print(f"\n[{i+1}/{len(indices)}] Processing sample {idx}...")

            # 1. Encode Source for Ref Flow
            img_src_highres = F.interpolate(img_src, size=(1152, 768), mode='bilinear', align_corners=False)
            _, latents_src = model.autoencoder(img_src_highres)
            latents_src = latents_src * cfg.model.vae_scale_factor

            # 2. Get Context
            context, feat_pose = model.get_context(img_src, pose_tgt, imgs_dino=img_dino, face_emb=face_emb)

            # 3. Init Latents (Noise)
            latents = torch.randn((1, 32, 36, 24), device=device)

            # 4. Sampling Loop
            for step in tqdm(range(num_steps), desc=f"Sampling", leave=False):
                t_input = torch.full((1,), step / num_steps, device=device, dtype=torch.float32)

                v_pred = model.forward_dit(latents, feat_pose, latents_src, t_input, context)
                v_pred = v_pred[:, :32, :, :]

                latents = latents + v_pred * dt

            # 5. Decode & Post-process
            # Apply latent scaling BEFORE dividing by vae_scale_factor
            scaled_latents = latents * args.latent_scale
            scaled_latents = scaled_latents / cfg.model.vae_scale_factor

            # Decode
            img_gen = model.autoencoder.decode(scaled_latents)
            img_gen = torch.clamp(img_gen, 0, 1)

            # Resize to 512
            img_gen_512 = F.interpolate(img_gen, size=(512, 512), mode='bilinear', antialias=True)

            # Apply contrast/brightness adjustment
            img_gen_adjusted = adjust_brightness_contrast(
                img_gen_512,
                brightness=args.brightness_adjust,
                contrast=args.contrast_scale
            )

            # Apply color matching if enabled
            if args.color_match:
                img_gen_matched = color_match_histogram(img_gen_adjusted, img_src_viz, mask=mask_fg)
            else:
                img_gen_matched = img_gen_adjusted

            # Apply white background if enabled
            if args.white_bg:
                white_bg = torch.ones_like(img_gen_matched)
                img_gen_final = img_gen_matched * mask_fg + white_bg * (1 - mask_fg)
            else:
                img_gen_final = img_gen_matched

            # Create comparison grid
            # Row 1: Source | Pose | Generated (raw) | Generated (adjusted) | Generated (final) | GT
            row_items = [
                img_src_viz,
                pose_viz,
                img_gen_512,           # Raw output
                img_gen_adjusted,      # After contrast/brightness fix
                img_gen_final,         # After all post-processing
                img_tgt_viz
            ]

            grid = torch.cat(row_items, dim=3)

            # Save
            save_path = os.path.join(args.output, f"fixed_sample_{idx}.png")
            save_image(grid, save_path)
            print(f"Saved: {save_path}")

            # Also save individual images
            save_image(img_gen_final, os.path.join(args.output, f"gen_only_{idx}.png"))

    print("\n" + "="*80)
    print("Inference Complete!")
    print(f"Results saved to: {args.output}")
    print("="*80)
    print("\n💡 Tips for further adjustment:")
    print(f"  - If still too much contrast: try --contrast_scale 0.80")
    print(f"  - If too dark: try --brightness_adjust 0.1")
    print(f"  - If colors wrong: try --latent_scale 0.88 or add --color_match")
    print(f"  - To remove background noise: add --white_bg")

if __name__ == "__main__":
    main()
