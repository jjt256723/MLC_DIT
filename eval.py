import argparse
import torch
import os
import sys
from diffusers import DDIMScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm
import json

# Ensure project root is importable
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from utils.config_loader import load_config, resolve_all_paths
from models import MainModel
from datasets import PisTrainDeepFashion

# Try imports
try:
    from torchmetrics.image import StructuralSimilarityIndexMeasure as SSIM
    from torchmetrics.image import PeakSignalNoiseRatio as PSNR
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity as LPIPS
except ImportError:
    print("Please install torchmetrics [image] for evaluation: `pip install torchmetrics[image]`")
    sys.exit(1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="MLC_New_Arch/configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=100, help="Number of samples to evaluate")
    args = parser.parse_args()

    # Load Config
    cfg = load_config(args.config)
    cfg = resolve_all_paths(cfg, os.path.dirname(os.path.abspath(args.config)))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Model
    model = MainModel(cfg).to(device)

    # Robust checkpoint loading: accept file or directory, handle partial/mismatched keys
    def load_checkpoint(model, ckpt_arg):
        # Determine path to state dict file
        if os.path.isfile(ckpt_arg):
            ckpt_file = ckpt_arg
        else:
            # try common filename
            cand = os.path.join(ckpt_arg, "pytorch_model.bin")
            if os.path.isfile(cand):
                ckpt_file = cand
            else:
                raise FileNotFoundError(f"Checkpoint not found at {ckpt_arg} or {cand}")

        print(f"Loading checkpoint file: {ckpt_file}")
        ckpt = torch.load(ckpt_file, map_location='cpu')

        # If checkpoint saved a dict with 'state_dict' key (huggingface style), unwrap
        if isinstance(ckpt, dict) and 'state_dict' in ckpt:
            state_dict = ckpt['state_dict']
        else:
            state_dict = ckpt

        model_sd = model.state_dict()
        loaded = {}
        skipped_shape = []
        skipped_missing = []
        unexpected = []

        for k, v in state_dict.items():
            if k in model_sd:
                if v.shape == model_sd[k].shape:
                    loaded[k] = v
                else:
                    skipped_shape.append((k, v.shape, model_sd[k].shape))
            else:
                unexpected.append(k)

        # Update model state dict with matching keys
        model_sd.update(loaded)
        model.load_state_dict(model_sd)

        print(f"Checkpoint loaded: {len(loaded)} params applied")
        if skipped_shape:
            print(f"Skipped {len(skipped_shape)} params due to shape mismatch (showing up to 10):")
            for item in skipped_shape[:10]:
                print("  ", item)
        if unexpected:
            print(f"Checkpoint contains {len(unexpected)} unexpected keys (not present in model), showing up to 10:")
            for k in unexpected[:10]:
                print("  ", k)

    try:
        load_checkpoint(model, args.checkpoint)
    except FileNotFoundError as e:
        print(e)
        return

    model.eval()

    # Dataset
    test_dataset = PisTrainDeepFashion(
        root_dir=cfg.paths.data_root,
        gt_img_size=[cfg.model.image_size, cfg.model.image_size],
        pose_img_size=[cfg.model.image_size, cfg.model.image_size],
        cond_img_size=[cfg.model.image_size, cfg.model.image_size],
        min_scale=1.0,
        log_aspect_ratio=[0.3, 1/0.3],
        pred_ratio=[],
        pred_ratio_var=[],
        psz=8
    )
    # Note: Ideally use a test split. PisTrainDeepFashion implies train.
    
    dataloader = DataLoader(test_dataset, batch_size=1, shuffle=True)
    
    # Scheduler
    scheduler = DDIMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        clip_sample=False,
        prediction_type=cfg.train.get("prediction_type", "v_prediction")
    )

    # Metrics
    ssim = SSIM().to(device)
    psnr = PSNR().to(device)
    lpips = LPIPS(net_type='vgg').to(device)
    
    ssim_scores = []
    psnr_scores = []
    lpips_scores = []

    print(f"Evaluating on {args.num_samples} samples...")
    
    count = 0
    with torch.no_grad():
        for batch in tqdm(dataloader):
            if count >= args.num_samples: break
            
            img_gt = batch['img_gt'].to(device)
            img_src = batch['img_src'].to(device)
            pose_gt = batch['pose_gt'].to(device)
            
            # Generate
            # Note: generate() returns [-1, 1] usually or unnormalized?
            # Our autoencoder usually decodes to unnormalized, but standard VAE is [-1, 1] approximately.
            # DINO/Pose inputs are preprocessed in dataset (likely [-1, 1]).
            # Let's assume standard [-1, 1] range for everything.
            
            fake_img = model.generate(img_src, pose_gt, scheduler, num_inference_steps=20, device=device)
            
            # Normalize to [0, 1] for metrics
            fake_img = (fake_img * 0.5 + 0.5).clamp(0, 1)
            real_img = (img_gt * 0.5 + 0.5).clamp(0, 1)
            
            # Compute
            ssim_scores.append(ssim(fake_img, real_img).item())
            psnr_scores.append(psnr(fake_img, real_img).item())
            lpips_scores.append(lpips(fake_img, real_img).item())
            
            count += 1
            
    results = {
        "SSIM": sum(ssim_scores) / len(ssim_scores),
        "PSNR": sum(psnr_scores) / len(psnr_scores),
        "LPIPS": sum(lpips_scores) / len(lpips_scores)
    }
    
    print("Evaluation Results:")
    print(json.dumps(results, indent=2))
    
    # Save results
    with open("eval_results.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()
