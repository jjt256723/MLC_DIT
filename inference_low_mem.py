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

    # Simple dilation to smooth mask
    kernel_size = 5
    padding = kernel_size // 2
    mask = F.max_pool2d(mask, kernel_size=kernel_size, stride=1, padding=padding)

    return mask

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint directory")
    parser.add_argument("--config", type=str, default="configs/config_latents_v2.yaml", help="Path to config file")
    parser.add_argument("--output", type=str, default="inference_results_low_mem", help="Output directory")
    parser.add_argument("--num_samples", type=int, default=4, help="Number of samples to generate")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size (keep at 1 for low memory)")
    args = parser.parse_args()

    # 0. Setup
    os.makedirs(args.output, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Print GPU memory info
    if torch.cuda.is_available():
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"Total GPU Memory: {total_mem:.2f} GB")

    # 1. Load Config
    cfg = load_config(args.config)
    cfg = resolve_all_paths(cfg, os.path.dirname(os.path.abspath(args.config)))

    # 2. Model Setup
    print("Loading model structure...")
    model = MainModel(cfg, load_autoencoder=True)
    model.to(device)
    model.eval()  # Set to eval mode early

    # 3. Load Weights (Priority: EMA > Standard)
    ema_path = os.path.join(args.checkpoint, "ema_model.bin")
    std_path = os.path.join(args.checkpoint, "pytorch_model.bin")

    if os.path.exists(ema_path):
        print(f"Loading EMA weights from {ema_path} ...")
        try:
            ema_model = EMAModel(model.parameters(), model_cls=MainModel, model_config=model.config if hasattr(model, 'config') else None)
            ema_model.to(device)
            ema_state_dict = torch.load(ema_path, map_location=device)
            ema_model.load_state_dict(ema_state_dict)
            ema_model.copy_to(model.parameters())
            print("EMA weights loaded and applied to model.")
            del ema_model, ema_state_dict
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"Failed to load EMA: {e}")
            print(f"Falling back to standard weights: {std_path}")
            state_dict = torch.load(std_path, map_location=device)
            model.load_state_dict(state_dict, strict=False)
            del state_dict
            torch.cuda.empty_cache()
    elif os.path.exists(std_path):
        print(f"Loading standard weights from {std_path} ...")
        state_dict = torch.load(std_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)
        del state_dict
        torch.cuda.empty_cache()
    else:
        print(f"Error: No checkpoint found at {args.checkpoint}")
        return

    # 4. Dataset
    print("Loading test dataset...")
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

    # Select random indices
    indices = np.random.choice(len(test_dataset), args.num_samples, replace=False)
    print(f"Generating samples for indices: {indices}")

    # 5. Inference Settings
    num_steps = 50
    dt = 1.0 / num_steps

    # Get vae_scale_factor from config
    vae_scale_factor = cfg.model.get('vae_scale_factor', 1.0)
    print(f"\nUsing vae_scale_factor: {vae_scale_factor}")
    print(f"This means NO post-processing adjustments needed for scale=1.0!\n")

    # 6. Generate samples ONE BY ONE to save memory
    with torch.no_grad():
        for i, idx in enumerate(indices):
            print(f"\n{'='*80}")
            print(f"Processing sample {i+1}/{len(indices)} (index: {idx})")
            print(f"{'='*80}")

            # Free memory before each sample
            torch.cuda.empty_cache()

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

            # Resize Pose for Viz (to 512 for saving)
            pose_viz = F.interpolate(pose_tgt, size=(512, 512), mode='nearest')

            # Generate Mask from Pose
            mask_fg = get_mask_from_pose(pose_viz, threshold=0.05)

            # --- Generation ---
            print("Encoding source image...")

            # 1. Encode Source for Ref Flow
            img_src_highres = F.interpolate(img_src, size=(1152, 768), mode='bilinear', align_corners=False)
            _, latents_src = model.autoencoder(img_src_highres)
            latents_src = latents_src * vae_scale_factor

            # Free memory
            del img_src_highres
            torch.cuda.empty_cache()

            # 2. Get Context
            print("Getting context embeddings...")
            context, feat_pose = model.get_context(img_src, pose_tgt, imgs_dino=img_dino, face_emb=face_emb)

            # Free memory
            del img_src, img_dino, face_emb
            torch.cuda.empty_cache()

            # 3. Init Latents (Noise)
            print("Initializing noise...")
            latents = torch.randn((1, 32, 36, 24), device=device)

            # 4. Sampling Loop
            print(f"Generating with {num_steps} steps...")
            for step in tqdm(range(num_steps), desc=f"Sampling", leave=False):
                t_input = torch.full((1,), step / num_steps, device=device, dtype=torch.float32)

                v_pred = model.forward_dit(latents, feat_pose, latents_src, t_input, context)
                v_pred = v_pred[:, :32, :, :]

                latents = latents + v_pred * dt

                # Free intermediate tensors
                del v_pred, t_input

            # Free context after generation
            del context, feat_pose, latents_src
            torch.cuda.empty_cache()

            # 5. Decode
            print("Decoding latents...")

            # For vae_scale_factor=1.0, no scaling needed
            # For other values, apply inverse scaling
            scaled_latents = latents / vae_scale_factor

            img_gen = model.autoencoder.decode(scaled_latents)
            img_gen = torch.clamp(img_gen, 0, 1)

            # Free latents
            del latents, scaled_latents
            torch.cuda.empty_cache()

            # Resize to 512 for saving
            img_gen_512 = F.interpolate(img_gen, size=(512, 512), mode='bilinear', antialias=True)

            # Apply white background
            white_bg = torch.ones_like(img_gen_512)
            img_gen_final = img_gen_512 * mask_fg + white_bg * (1 - mask_fg)

            # 6. Create comparison grid
            # Format: Source | Pose | Generated | Generated+WhiteBG | GT
            row_items = [
                F.interpolate(img_src_viz, size=(512, 512), mode='bilinear', antialias=True),
                pose_viz,
                img_gen_512,
                img_gen_final,
                F.interpolate(img_tgt_viz, size=(512, 512), mode='bilinear', antialias=True)
            ]

            grid = torch.cat(row_items, dim=3)

            # Save grid
            save_path = os.path.join(args.output, f"sample_{idx}.png")
            save_image(grid, save_path)
            print(f"✅ Saved: {save_path}")

            # Also save individual generated image
            save_image(img_gen_final, os.path.join(args.output, f"gen_only_{idx}.png"))

            # Free all tensors for this sample
            del img_src_viz, img_tgt_viz, pose_viz, mask_fg
            del img_gen, img_gen_512, img_gen_final, white_bg
            del row_items, grid
            torch.cuda.empty_cache()

            # Print memory usage
            if torch.cuda.is_available():
                allocated = torch.cuda.memory_allocated(0) / 1024**3
                reserved = torch.cuda.memory_reserved(0) / 1024**3
                print(f"GPU Memory: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")

    print("\n" + "="*80)
    print("✅ Inference Complete!")
    print(f"Results saved to: {args.output}")
    print("="*80)

    # Final memory cleanup
    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
