import argparse
import os
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from skimage import exposure
from torchvision.utils import save_image, make_grid
from tqdm import tqdm
from diffusers import DDPMScheduler

# Import project modules
from utils.config_loader import load_config, resolve_all_paths
from models import MainModel
from datasets import PisTestDeepFashionLatents

def main():
    # 0. Setup
    # Hardcoded for quick check, or use argparse if flexible
    checkpoint_path = "/disk/disk1/jjt/MLC_DIT/configs/outputs/dc_ae_dit_latents_v1/checkpoint-103/pytorch_model.bin"
    config_path = "configs/config_latents.yaml"
    output_dir = "eval_results"
    os.makedirs(output_dir, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Load Config
    cfg = load_config(config_path)
    # Resolve paths (assuming run from project root)
    cfg = resolve_all_paths(cfg, os.path.dirname(os.path.abspath(config_path)))

    # 2. Model Setup
    print("Loading model...")
    # Load Autoencoder (needed for decoding latents to images)
    model = MainModel(cfg, load_autoencoder=True)

    # Load Weights
    if os.path.exists(checkpoint_path):
        print(f"Loading weights from {checkpoint_path}")
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(state_dict, strict=False) # strict=False in case of extra keys
    else:
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return

    model.to(device)
    model.eval()

    # 3. Dataset (Test)
    print("Loading test dataset...")
    data_root = cfg.paths.data_root
    latents_root = cfg.paths.dcae_latents_root

    # Config values
    img_size = cfg.model.image_size
    if isinstance(img_size, int): img_size = [img_size, img_size]

    test_dataset = PisTestDeepFashionLatents(
        data_root=data_root,
        latents_root=latents_root,
        pose_img_size=img_size, # [1152, 768]
        cond_img_size=[256, 256],
        test_img_size=img_size
    )

    # Pick a few random samples
    indices = np.random.choice(len(test_dataset), 4, replace=False)
    # Or fixed indices for consistency
    # indices = [0, 1, 2, 3]

    print(f"Generating samples for indices: {indices}")

    # 4. Inference Loop
    # Simple Euler Solver for Flow Matching
    # z_t = z_0 + t * v
    # dt = 1/steps
    # z_{t+dt} = z_t + v(z_t, t) * dt

    num_steps = 50
    dt = 1.0 / num_steps

    with torch.no_grad():
        for i, idx in enumerate(indices):
            sample = test_dataset[idx]

            # Prepare inputs
            # img_src: (3, H, W) -> (1, 3, H, W)
            img_src = sample['img_cond_from'].unsqueeze(0).to(device)
            img_dino = sample['img_cond_dinor'].unsqueeze(0).to(device)
            pose_tgt = sample['pose_img_to'].unsqueeze(0).to(device)
            face_emb = torch.from_numpy(sample['face_emb']).unsqueeze(0).to(device) # (1, 1, 512)

            # Note: Test dataset doesn't return latents_src (Reference).
            # We need to compute it or load it?
            # PisTestDeepFashionLatents currently returns images.
            # To use Reference Flow, we ideally need latents of src image.
            # Let's check if we can get it or if we encode it on the fly.
            # MainModel has self.autoencoder.encode.

            # Encode Source Image for Reference Flow
            # Dataset returns 'img_src' which is 512x512 resized for viz,
            # or 'img_cond' which is 256x256.
            # We need high-res source for encoding latents?
            # Config says input is 1152x768.
            # Let's load high-res source image manually if dataset doesn't provide it clearly
            # OR just upscale img_cond? No, quality loss.
            # PisTestDeepFashionLatents loads images. Let's use 'img_gt' logic but for src.
            # Actually, let's just use what we have or skip ref flow for a quick check if complicated.
            # But MainModel expects ref_latents.

            # Workaround: Use img_src (dataset returns 'img_src' as tensor)
            # But wait, dataset 'img_src' is resized to 512x512.
            # Our model expects 1152x768 latents (36x24).
            # If we encode 512x512, we get 16x16 latents. Size mismatch!

            # Solution: We MUST use correct size input for reference.
            # For now, let's just initialize ref_latents as zeros to see if Main Stream works.
            # Or Resize img_src to 1152x768 and encode.

            # Resize for encoding
            img_src_highres = F.interpolate(img_src, size=(1152, 768), mode='bilinear', align_corners=False)
            _, latents_src = model.autoencoder(img_src_highres) # (1, 32, 36, 24)
            latents_src = latents_src * cfg.model.vae_scale_factor

            # 1. Get Context
            context, feat_pose = model.get_context(img_src, pose_tgt, imgs_dino=img_dino, face_emb=face_emb)

            # 2. Init Latents (Noise)
            # Size: [36, 24]
            latent_h, latent_w = 36, 24
            latents = torch.randn((1, 32, latent_h, latent_w), device=device)

            # 3. Sampling (Euler)
            print(f"Sampling image {i+1}/{len(indices)}...")
            for step in tqdm(range(num_steps)):
                t_curr = step / num_steps
                t_tensor = torch.full((1,), t_curr, device=device, dtype=torch.float32)

                # Predict velocity
                # forward_dit(noisy_latents, pose_feats, ref_latents, t, context)
                v_pred = model.forward_dit(latents, feat_pose, latents_src, t_tensor, context)
                v_pred = v_pred[:, :32, :, :] # Slice

                # Update: z_{t+1} = z_t + v * dt
                latents = latents + v_pred * dt

            # Prepare visualization images (moved up for color matching)
            img_src_viz = sample['img_src'].unsqueeze(0).to(device)
            img_src_viz = img_src_viz * 0.5 + 0.5

            # 4. Decode with Scaling Test and Color Matching
            decoded_imgs = []
            test_scales = [1.0, 0.9] # Test original and 90% intensity

            for s in test_scales:
                # Apply scale adjustment
                scaled_latents = latents * s
                # Unscale VAE factor
                scaled_latents = scaled_latents / cfg.model.vae_scale_factor

                img_gen = model.autoencoder.decode(scaled_latents)
                img_gen = torch.clamp(img_gen, 0, 1)
                img_gen_resized = F.interpolate(img_gen, size=(512, 512), mode='bilinear')
                decoded_imgs.append(img_gen_resized)

                # Add color matched version for scale 0.9
                if s == 0.9:
                    try:
                        # Convert to numpy
                        gen_np = img_gen_resized.squeeze(0).permute(1, 2, 0).cpu().numpy()
                        src_np = img_src_viz.squeeze(0).permute(1, 2, 0).cpu().numpy()
                        # Match histograms
                        matched = exposure.match_histograms(gen_np, src_np, channel_axis=-1)
                        # Back to tensor
                        matched_tensor = torch.from_numpy(matched).permute(2, 0, 1).unsqueeze(0).float().to(device)
                        decoded_imgs.append(matched_tensor)
                    except Exception as e:
                        print(f"Color matching failed: {e}")

            # 5. Save
            # Pose is 1152x768 (tensor), resize to 512x512
            pose_viz = F.interpolate(pose_tgt, size=(512, 512), mode='nearest')

            img_tgt_viz = sample['img_tgt'].unsqueeze(0).to(device)
            img_tgt_viz = img_tgt_viz * 0.5 + 0.5

            # Grid: Source | Pose | Gen(1.0) | Gen(0.9) | Gen(0.9)+Color | GT
            row_items = [img_src_viz, pose_viz] + decoded_imgs + [img_tgt_viz]
            row = torch.cat(row_items, dim=3)
            save_path = os.path.join(output_dir, f"eval_sample_{idx}.png")
            save_image(row, save_path)
            print(f"Saved to {save_path}")

    print("Evaluation complete.")

if __name__ == "__main__":
    main()
