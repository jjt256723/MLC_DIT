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
import torchvision.transforms as T

from utils.config_loader import load_config, get_abs_path, resolve_all_paths
from models import MainModel
from datasets import PisTrainDeepFashionLatents
from diffusers import DDPMScheduler

logger = logging.getLogger(__name__)

# DEBUG: Check loaded module path
import datasets
print(f"DEBUG: datasets package loaded from: {datasets.__file__}")


def compute_min_snr_weights(timesteps, snr_gamma=5.0):
    """
    Compute Min-SNR weighting for loss balancing.
    Based on: "Efficient Diffusion Training via Min-SNR Weighting Strategy"

    Args:
        timesteps: (B,) tensor of timesteps in [0, 1]
        snr_gamma: gamma parameter (typically 5.0)

    Returns:
        weights: (B,) tensor of loss weights
    """
    # Convert timesteps to SNR (Signal-to-Noise Ratio)
    # For flow matching with linear interpolation:
    # At t=0: pure noise, SNR → 0
    # At t=1: pure data, SNR → ∞
    # SNR approximation: (1-t)^2 / t^2

    # Add small epsilon to avoid division by zero
    eps = 1e-6
    t = timesteps.clamp(eps, 1.0 - eps)

    # SNR = (1-t)^2 / t^2
    snr = ((1 - t) / t) ** 2

    # Min-SNR weight: min(SNR, gamma) / SNR
    snr_weight = torch.minimum(snr, torch.full_like(snr, snr_gamma)) / snr

    return snr_weight


def compute_color_consistency_loss(pred_latents, target_latents):
    """
    Compute color consistency loss in latent space.
    Encourages the model to preserve color distribution.

    Args:
        pred_latents: (B, C, H, W) predicted latents
        target_latents: (B, C, H, W) target latents

    Returns:
        loss: scalar color consistency loss
    """
    # Compute channel-wise mean and std
    pred_mean = pred_latents.mean(dim=(2, 3))  # (B, C)
    pred_std = pred_latents.std(dim=(2, 3))    # (B, C)

    target_mean = target_latents.mean(dim=(2, 3))
    target_std = target_latents.std(dim=(2, 3))

    # L2 loss on statistics
    mean_loss = F.mse_loss(pred_mean, target_mean)
    std_loss = F.mse_loss(pred_std, target_std)

    return mean_loss + std_loss


class ColorJitterLatents:
    """
    Apply color jitter to latents (simulated).
    Since we can't directly apply color transforms to latents,
    we'll apply subtle noise-based perturbations.
    """
    def __init__(self, brightness=0.0, contrast=0.0):
        self.brightness = brightness
        self.contrast = contrast

    def __call__(self, latents):
        if self.brightness > 0:
            # Add uniform noise scaled by brightness range
            brightness_factor = 1.0 + (torch.rand(1).item() - 0.5) * 2 * self.brightness
            latents = latents * brightness_factor

        if self.contrast > 0:
            # Scale around mean
            mean = latents.mean()
            contrast_factor = 1.0 + (torch.rand(1).item() - 0.5) * 2 * self.contrast
            latents = (latents - mean) * contrast_factor + mean

        return latents


def main():
    parser = argparse.ArgumentParser(description="Train DC-AE + DiT V2 (Color/Contrast Optimized)")
    parser.add_argument("--config", type=str, default="configs/config_latents_v2.yaml", help="Path to config file")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Path to checkpoint directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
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

    # Set seed
    if args.seed is not None:
        set_seed(args.seed)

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
    logger.info("=" * 80)
    logger.info("Training with V2 Configuration (Color/Contrast Optimized)")
    logger.info("=" * 80)
    logger.info(f"VAE Scale Factor: {cfg.model.get('vae_scale_factor', 1.0)}")
    logger.info(f"Noise Offset: {cfg.train.get('noise_offset', 0.1)}")
    logger.info(f"Min-SNR Weighting: {cfg.train.get('use_min_snr_weighting', False)}")
    logger.info(f"Color Loss: {cfg.train.get('use_color_loss', False)}")
    logger.info(f"Latent Clipping: {cfg.train.get('clip_latents', False)}")
    logger.info("=" * 80)

    # 3. Model Setup
    model = MainModel(cfg, load_autoencoder=False)

    # Create EMA Model
    if cfg.train.get('use_ema', True):
        ema_model = EMAModel(
            model.parameters(),
            decay=cfg.train.get('ema_decay', 0.9999),
            model_cls=MainModel,
            model_config=model.config if hasattr(model, 'config') else None
        )
    else:
        ema_model = None

    # Noise Scheduler
    noise_scheduler = DDPMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        clip_sample=False,
        prediction_type=cfg.train.prediction_type
    )

    # 4. Optimizer
    optimizer_config = cfg.train.get('optimizer', {})
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.train.lr),
        betas=optimizer_config.get('betas', [0.9, 0.999]),
        weight_decay=optimizer_config.get('weight_decay', 0.01),
        eps=optimizer_config.get('eps', 1e-8)
    )

    # 5. Dataset & Dataloader
    data_root = cfg.paths.data_root
    latents_root = cfg.paths.dcae_latents_root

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
    model, optimizer, train_dataloader = accelerator.prepare(
        model, optimizer, train_dataloader
    )

    if ema_model is not None:
        ema_model.to(accelerator.device)

    # Resume from checkpoint
    start_epoch = 0
    if args.resume_from_checkpoint:
        logger.info(f"Resuming from checkpoint: {args.resume_from_checkpoint}")
        unwrapped_model = accelerator.unwrap_model(model)
        weights_path = os.path.join(args.resume_from_checkpoint, "pytorch_model.bin")
        if os.path.exists(weights_path):
            state_dict = torch.load(weights_path, map_location="cpu")
            unwrapped_model.load_state_dict(state_dict)
            logger.info("Loaded model weights successfully.")

        if ema_model is not None:
            ema_path = os.path.join(args.resume_from_checkpoint, "ema_model.bin")
            if os.path.exists(ema_path):
                ema_state_dict = torch.load(ema_path, map_location="cpu")
                ema_model.load_state_dict(ema_state_dict)
                ema_model.to(accelerator.device)  # Fix: Move EMA to GPU after loading
                logger.info("Loaded EMA weights successfully and moved to device.")

        try:
            dirname = os.path.basename(os.path.normpath(args.resume_from_checkpoint))
            if dirname.startswith("checkpoint-"):
                start_epoch = int(dirname.split("-")[1])
                logger.info(f"Resuming from epoch {start_epoch}")
        except Exception as e:
            logger.warning(f"Could not parse epoch from checkpoint path: {e}")

    # 7. Training Config
    num_epochs = cfg.train.epochs
    global_step = start_epoch * len(train_dataloader)

    # Get training hyperparameters
    scale_factor = cfg.model.get('vae_scale_factor', 1.0)
    noise_offset_strength = cfg.train.get('noise_offset', 0.2)
    use_min_snr = cfg.train.get('use_min_snr_weighting', False)
    min_snr_gamma = cfg.train.get('min_snr_gamma', 5.0)
    use_color_loss = cfg.train.get('use_color_loss', False)
    color_loss_weight = cfg.train.get('color_loss_weight', 0.05)
    clip_latents = cfg.train.get('clip_latents', False)
    latent_clip_value = cfg.train.get('latent_clip_value', 10.0)
    max_grad_norm = cfg.train.get('max_grad_norm', 1.0)
    use_masked_loss = cfg.train.get('use_masked_loss', True)
    bg_weight = cfg.train.get('background_loss_weight', 0.1)

    # Data augmentation
    aug_config = cfg.train.get('data_augmentation', {})
    if aug_config.get('enabled', False):
        brightness_range = aug_config.get('brightness_range', [0.95, 1.05])
        contrast_range = aug_config.get('contrast_range', [0.95, 1.05])
        brightness_aug = (brightness_range[1] - brightness_range[0]) / 2
        contrast_aug = (contrast_range[1] - contrast_range[0]) / 2
        latent_augment = ColorJitterLatents(brightness=brightness_aug, contrast=contrast_aug)
    else:
        latent_augment = None

    logger.info("***** Running Training V2 *****")
    logger.info(f"  Num epochs = {num_epochs}")
    logger.info(f"  Start epoch = {start_epoch}")
    logger.info(f"  Batch size = {cfg.train.batch_size}")
    logger.info(f"  Total optimization steps = {num_epochs * len(train_dataloader)}")

    # 8. Training Loop
    for epoch in range(start_epoch, num_epochs):
        model.train()
        progress_bar = tqdm(total=len(train_dataloader), disable=not accelerator.is_local_main_process)
        progress_bar.set_description(f"Epoch {epoch}")

        epoch_loss = 0.0
        epoch_color_loss = 0.0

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
                mask = batch.get('mask')

                # 2. Scale latents
                latents = latents * scale_factor
                latents_src = latents_src * scale_factor

                # Optional: Apply data augmentation to latents
                if latent_augment is not None and torch.rand(1).item() < 0.5:
                    latents = latent_augment(latents)

                # 3. Clip latents if enabled
                if clip_latents:
                    latents = torch.clamp(latents, -latent_clip_value, latent_clip_value)
                    latents_src = torch.clamp(latents_src, -latent_clip_value, latent_clip_value)

                # 4. Flow Matching Setup
                z1 = latents
                z0 = torch.randn_like(z1)
                bsz = z1.shape[0]

                # Enhanced Noise Offset
                noise_offset = noise_offset_strength * torch.randn(bsz, z1.shape[1], 1, 1, device=z1.device)
                z0 = z0 + noise_offset

                # 5. Sample Timesteps
                t = torch.rand((bsz,), device=z1.device)
                t_expanded = t.view(bsz, 1, 1, 1)

                # 6. Interpolate
                noisy_latents = (1 - t_expanded) * z0 + t_expanded * z1

                # 7. Get Condition Context
                inner_model = model.module if hasattr(model, "module") else model
                context, feat_pose = inner_model.get_context(imgs_src, poses_gt, imgs_dino=imgs_dino, face_emb=face_emb)

                # 8. Model Prediction
                model_output = inner_model.forward_dit(noisy_latents, feat_pose, latents_src, t, context)
                model_output = model_output[:, :32, :, :]

                # 9. Compute Target
                target = z1 - z0

                # 10. Base Loss (MSE)
                loss_element = (model_output.float() - target.float()) ** 2
                loss_mean = loss_element.mean(dim=1, keepdim=True)

                # 11. Apply Masked Loss if enabled
                if use_masked_loss and mask is not None:
                    latent_h, latent_w = latents.shape[2], latents.shape[3]
                    mask_latent = F.interpolate(mask.float(), size=(latent_h, latent_w), mode='nearest')
                    mask_latent = F.max_pool2d(mask_latent, kernel_size=3, stride=1, padding=1)
                    mask_latent = mask_latent.to(loss_mean.device)

                    weights = mask_latent * 1.0 + (1 - mask_latent) * bg_weight
                    loss_base = (loss_mean * weights).mean()
                else:
                    loss_base = loss_mean.mean()

                # 12. Apply Min-SNR Weighting
                if use_min_snr:
                    snr_weights = compute_min_snr_weights(t, snr_gamma=min_snr_gamma)
                    snr_weights = snr_weights.view(bsz, 1, 1, 1)
                    loss_base = (loss_base * snr_weights.mean()).mean()

                # 13. Color Consistency Loss
                loss_color = torch.tensor(0.0, device=loss_base.device)
                if use_color_loss:
                    # Reconstruct predicted z1: z1_pred = noisy_latents + model_output * t_expanded
                    z1_pred = noisy_latents + model_output * t_expanded
                    loss_color = compute_color_consistency_loss(z1_pred, z1)

                # 14. Total Loss
                loss = loss_base + color_loss_weight * loss_color

                # 15. Backward
                accelerator.backward(loss)

                # 16. Gradient Clipping
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)

                # 17. Optimizer Step
                optimizer.step()
                optimizer.zero_grad()

                # 18. EMA Update
                if ema_model is not None and accelerator.sync_gradients:
                    ema_model.step(model.parameters())

            # Logging
            epoch_loss += loss.detach().item()
            if use_color_loss:
                epoch_color_loss += loss_color.detach().item()

            logs = {
                "loss": loss.detach().item(),
                "lr": optimizer.param_groups[0]['lr'],
                "epoch": epoch
            }
            if use_color_loss:
                logs["color_loss"] = loss_color.detach().item()

            progress_bar.update(1)
            progress_bar.set_postfix(**logs)

            global_step += 1

            # Log every N steps
            if global_step % cfg.get('logging', {}).get('log_every_n_steps', 50) == 0:
                accelerator.log(logs, step=global_step)

        progress_bar.close()

        # Epoch Summary
        avg_loss = epoch_loss / len(train_dataloader)
        logger.info(f"Epoch {epoch} - Avg Loss: {avg_loss:.6f}")
        if use_color_loss:
            avg_color_loss = epoch_color_loss / len(train_dataloader)
            logger.info(f"Epoch {epoch} - Avg Color Loss: {avg_color_loss:.6f}")

        # Save checkpoint
        if (epoch + 1) % cfg.train.save_every_n_epochs == 0:
            if accelerator.is_main_process:
                save_dir = os.path.join(cfg.project.output_dir, cfg.project.run_name, f"checkpoint-{epoch+1}")
                os.makedirs(save_dir, exist_ok=True)

                unwrapped_model = accelerator.unwrap_model(model)
                torch.save(unwrapped_model.state_dict(), os.path.join(save_dir, "pytorch_model.bin"))

                if ema_model is not None:
                    torch.save(ema_model.state_dict(), os.path.join(save_dir, "ema_model.bin"))

                logger.info(f"Saved checkpoint to {save_dir}")

    logger.info("Training Complete!")


if __name__ == "__main__":
    main()
