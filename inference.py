import argparse
import torch
import os
import sys
from diffusers import DDPMScheduler, DDIMScheduler
from torchvision.utils import save_image
from PIL import Image
import torchvision.transforms as T

# Add project root to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from MLC_New_Arch.utils.config_loader import load_config, resolve_all_paths
from MLC_New_Arch.models import MainModel

def preprocess_image(image_path, size=512):
    img = Image.open(image_path).convert('RGB')
    transform = T.Compose([
        T.Resize((size, size)),
        T.ToTensor(),
        T.Normalize([0.5], [0.5])
    ])
    return transform(img).unsqueeze(0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="MLC_New_Arch/configs/config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint folder (accelerate save)")
    parser.add_argument("--src", type=str, required=True, help="Path to source image")
    parser.add_argument("--pose", type=str, required=True, help="Path to pose image")
    parser.add_argument("--out", type=str, default="generated.png")
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()

    # Load Config
    cfg = load_config(args.config)
    cfg = resolve_all_paths(cfg, os.path.dirname(os.path.abspath(args.config)))
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load Model
    model = MainModel(cfg).to(device)
    
    # Load Weights (Accelerate saves usually state_dict inside pytorch_model.bin or similar, or split)
    # Assuming standard loading. If saved via accelerometer.save_state, it saves a folder.
    # We might need to handle loading carefully.
    # For now, simplistic load:
    load_path = os.path.join(args.checkpoint, "pytorch_model.bin")
    if os.path.exists(load_path):
        state_dict = torch.load(load_path, map_location=device)
        model.load_state_dict(state_dict)
    else:
        print(f"Warning: pytorch_model.bin not found in {args.checkpoint}. Trying to load directly if it is a file.")
        if os.path.isfile(args.checkpoint):
             state_dict = torch.load(args.checkpoint, map_location=device)
             model.load_state_dict(state_dict)

    model.eval()
    
    # Setup Scheduler (Inference Time usually uses DDIM for speed)
    scheduler = DDIMScheduler(
        num_train_timesteps=1000,
        beta_start=0.00085,
        beta_end=0.012,
        beta_schedule="scaled_linear",
        clip_sample=False,
        prediction_type=cfg.train.get("prediction_type", "v_prediction")
    )
    
    # Process Inputs
    img_src = preprocess_image(args.src, cfg.model.image_size).to(device)
    pose_tgt = preprocess_image(args.pose, cfg.model.image_size).to(device)
    
    print("Generating...")
    with torch.no_grad():
        output = model.generate(
            img_src=img_src, 
            pose_tgt=pose_tgt, 
            scheduler=scheduler, 
            num_inference_steps=args.steps,
            device=device
        )
        
    # Un-normalize and Save
    output = (output * 0.5 + 0.5).clamp(0, 1)
    save_image(output, args.out)
    print(f"Saved to {args.out}")

if __name__ == "__main__":
    main()
