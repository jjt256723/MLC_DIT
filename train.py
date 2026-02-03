import argparse
import logging
import os
import sys
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from diffusers.training_utils import EMAModel

from utils.config_loader import load_config, get_abs_path, resolve_all_paths
from models import MainModel
# Import from local project datasets
from datasets import PisTrainDeepFashionLatents
from diffusers import DDPMScheduler

logger = logging.getLogger(__name__)

# DEBUG: Check loaded module path
import datasets
print(f"DEBUG: datasets package loaded from: {datasets.__file__}")


def main():
    parser = argparse.ArgumentParser(description="Train DC-AE + DiT (with EMA & Masked Loss)")
    parser.add_argument("--config", type=str, default="MLC_DIT/configs/config_latents.yaml", help="Path to config file")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Path to checkpoint directory")
    args = parser.parse_args()

    # 1. Load Configuration
    cfg = load_config(args.config)
    cfg = resolve_all_paths(cfg, os.path.dirname(os.path.abspath(args.config)))

    # 2. Setup Accelerator
    accelerator = Accelerator(
        mixed_precision=cfg.train.mixed_precision,
        gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
        log_with="tensorboard",
        project_dir=cfg.project.output_dir
    )

    # Logging setup
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )

    # Add FileHandler to save logs to disk
    if accelerator.is_main_process:
        log_dir = os.path.join(cfg.project.output_dir, cfg.project.run_name)
        os.makedirs(log_dir, exist_ok=True)
        file_handler = logging.FileHandler(os.path.join(log_dir, "training.log"))
        file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s", datefmt="%m/%d/%Y %H:%M:%S"))
        logging.getLogger().addHandler(file_handler)

    logger.info(accelerator.state)

    # 3. Model Setup
    model = MainModel(cfg, load_autoencoder=False)  # 训练时不加载 DC-AE，节省显存

    # Create EMA Model
    # Decay 0.9999 is standard for high quality generation
    ema_model = EMAModel(
        model.parameters(),
        decay=0.9999,
        model_cls=MainModel,
        model_config=model.config if hasattr(model, 'config') else None
    )

    # Noise Scheduler (DDPMScheduler for training)
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        clip_sample=False,
        prediction_type=cfg.train.prediction_type
    )

    # 4. Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg.train.lr))

    # 5. Dataset & Dataloader
    data_root = cfg.paths.data_root
    latents_root = cfg.paths.dcae_latents_root

    # Handle image_size
    img_size = cfg.model.image_size
    if isinstance(img_size, int):
        img_size = [img_size, img_size]

    train_dataset = PisTrainDeepFashionLatents(
        data_root=data_root,
        latents_root=latents_root,
        pose_img_size=img_size,
        cond_img_size=[256, 256]
    )

    train_dataloader = DataLoader(
        train_dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        drop_last=True,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
    )

    # 6. Prepare with Accelerator
    # Note: We do NOT prepare ema_model with accelerator, it tracks parameters manually
    model, optimizer, train_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader
    )

    # Move EMA to device
    ema_model.to(accelerator.device)

    # Resume from checkpoint
    start_epoch = 0
    if args.resume_from_checkpoint:
        logger.info(f"Resuming from checkpoint: {args.resume_from_checkpoint}")
        # Load model weights
        unwrapped_model = accelerator.unwrap_model(model)
        weights_path = os.path.join(args.resume_from_checkpoint, "pytorch_model.bin")
        if os.path.exists(weights_path):
            state_dict = torch.load(weights_path, map_location="cpu")
            unwrapped_model.load_state_dict(state_dict)
            logger.info("Loaded model weights successfully.")
        else:
            logger.warning(f"No pytorch_model.bin found in {args.resume_from_checkpoint}")

        # Load EMA weights if available
        ema_path = os.path.join(args.resume_from_checkpoint, "ema_model.bin")
        if os.path.exists(ema_path):
            ema_state_dict = torch.load(ema_path, map_location="cpu")
            ema_model.load_state_dict(ema_state_dict)
            logger.info("Loaded EMA weights successfully.")
        else:
            logger.warning(f"No ema_model.bin found in {args.resume_from_checkpoint}. Initializing EMA from current model.")
            # If no EMA found, init with current loaded weights
            ema_model = EMAModel(model.parameters(), decay=0.9999, model_cls=MainModel)
            ema_model.to(accelerator.device)

        # Try to parse epoch
        try:
            dirname = os.path.basename(os.path.normpath(args.resume_from_checkpoint))
            if dirname.startswith("checkpoint-"):
                start_epoch = int(dirname.split("-")[1]) + 1
                logger.info(f"Resuming from epoch {start_epoch}")
        except Exception as e:
            logger.warning(f"Could not parse epoch from checkpoint path: {e}")

    # 7. Training Loop
    num_epochs = cfg.train.epochs
    global_step = start_epoch * len(train_dataloader)

    logger.info("***** Running training (Pro Mode: EMA + Masked Loss) *****")
    logger.info(f"  Num epochs = {num_epochs}")
    logger.info(f"  Start epoch = {start_epoch}")

    for epoch in range(start_epoch, num_epochs):
        model.train()
        progress_bar = tqdm(total=len(train_dataloader), disable=not accelerator.is_local_main_process)
        progress_bar.set_description(f"Epoch {epoch}")

        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(model):
                # 1. Get Inputs
                latents = batch['latents_tgt']
                latents_src = batch.get('latents_src')
                if latents_src is None:
                     latents_src = torch.zeros_like(latents)

                imgs_src = batch['img_cond']
                imgs_dino = batch['img_cond_dinor']
                poses_gt = batch['pose_img_tgt']
                face_emb = batch['face_emb']

                # Get Mask (B, 1, H_img, W_img)
                mask = batch.get('mask')

                # Scale latents
                scale_factor = cfg.model.get('vae_scale_factor', 1.0)
                latents = latents * scale_factor
                latents_src = latents_src * scale_factor

                # 3. Flow Matching Setup
                z1 = latents
                z0 = torch.randn_like(z1)
                bsz = z1.shape[0]

                # Add Noise Offset (0.1 strength) to fix color shift/contrast issues
                # This helps the model generate pure black/white by shifting the noise mean
                noise_offset = 0.1 * torch.randn(bsz, z1.shape[1], 1, 1, device=z1.device)
                z0 = z0 + noise_offset

                # 4. Sample Timesteps (Continuous Uniform)
                t = torch.rand((bsz,), device=z1.device)
                t_expanded = t.view(bsz, 1, 1, 1)

                # 5. Interpolate (Linear Trajectory)
                noisy_latents = (1 - t_expanded) * z0 + t_expanded * z1

                # 6. Get Condition Context
                # Access underlying model for custom methods to avoid DDP AttributeError
                inner_model = model.module if hasattr(model, "module") else model
                context, feat_pose = inner_model.get_context(imgs_src, poses_gt, imgs_dino=imgs_dino, face_emb=face_emb)

                # 7. Model Prediction (Predict Velocity v)
                model_output = inner_model.forward_dit(noisy_latents, feat_pose, latents_src, t, context)

                # Slicing: Keep only Latent channels (first 32)
                model_output = model_output[:, :32, :, :]

                # 8. Compute Target
                target = z1 - z0

                # 9. Loss Calculation (Masked MSE)
                # Compute raw squared error (element-wise)
                loss_element = (model_output.float() - target.float()) ** 2 # (B, 32, h, w)
                loss_mean = loss_element.mean(dim=1, keepdim=True) # Average over channels -> (B, 1, h, w)

                if mask is not None:
                    # Resize mask to latent size: (B, 1, H, W) -> (B, 1, h, w)
                    # Use nearest to keep it binary-ish
                    latent_h, latent_w = latents.shape[2], latents.shape[3]
                    mask_latent = F.interpolate(mask.float(), size=(latent_h, latent_w), mode='nearest')

                    # Dilation: Expand mask to cover loose clothing
                    # 3x3 kernel expands by 1 latent pixel (~32 image pixels)
                    mask_latent = F.max_pool2d(mask_latent, kernel_size=3, stride=1, padding=1)

                    mask_latent = mask_latent.to(loss_mean.device)

                    # Weighted Loss: Foreground * 1.0 + Background * 0.1
                    # This focuses training on the person, not the white wall
                    bg_weight = 0.1
                    weights = mask_latent * 1.0 + (1 - mask_latent) * bg_weight

                    loss = (loss_mean * weights).mean()
                else:
                    # Fallback to standard MSE if no mask
                    loss = loss_mean.mean()

                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad()

                # 10. Update EMA
                if accelerator.sync_gradients:
                    ema_model.step(model.parameters())

            progress_bar.update(1)

            # Log stats
            if global_step % 100 == 0 and accelerator.is_main_process:
                logs = {"loss": loss.detach().item(), "lr": optimizer.param_groups[0]["lr"]}
                progress_bar.set_postfix(**logs)
                accelerator.log(logs, step=global_step)

                logger.info(f"\n[Step {global_step}] Stats:")
                logger.info(f"  Latents (z1): mean={z1.mean().item():.4f}, std={z1.std().item():.4f}")
                logger.info(f"  Target (v):   mean={target.mean().item():.4f}, std={target.std().item():.4f}")
                logger.info(f"  Pred (v):     mean={model_output.mean().item():.4f}, std={model_output.std().item():.4f}")
                if face_emb is not None:
                    logger.info(f"  Face ID:      std={face_emb.std().item():.4f}")

            global_step += 1

        # Save checkpoint
        if accelerator.is_main_process:
            save_path = os.path.join(cfg.project.output_dir, cfg.project.run_name, f"checkpoint-{epoch}")
            os.makedirs(save_path, exist_ok=True)

            # Save unwrapped model
            unwrapped_model = accelerator.unwrap_model(model)
            torch.save(unwrapped_model.state_dict(), os.path.join(save_path, "pytorch_model.bin"))

            # Save EMA model
            torch.save(ema_model.state_dict(), os.path.join(save_path, "ema_model.bin"))

            logger.info(f"Saved state and EMA to {save_path}")

if __name__ == "__main__":
    main()
