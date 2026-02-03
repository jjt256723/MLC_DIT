import argparse
import os
import glob
import sys
import torch
from PIL import Image
from tqdm import tqdm
import torchvision.transforms as transforms
import numpy as np

# Add project root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Import DC-AE model wrapper
try:
    from models.dc_ae import DeepCompressionAE
except ImportError:
    print(
        "Error: Could not import models.dc_ae. Make sure you are running this from the project root or tools directory.")
    sys.exit(1)

from torch.utils.data import Dataset, DataLoader


class ImageDataset(Dataset):
    def __init__(self, image_paths, transform):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            img = Image.open(img_path).convert('RGB')
            img_tensor = self.transform(img)
            return img_tensor, img_path
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return dummy tensor and None path to handle in collate or loop
            return torch.zeros((3, 1152, 768)), "ERROR"


def encode_images(data_root, output_root, img_size=(1152, 768), batch_size=4, device='cuda'):
    """
    Encodes images from data_root/train_highres and data_root/test_highres to latents.
    """

    # 1. Initialize Model
    print(f"Initializing DC-AE model on {device}...")
    try:
        model = DeepCompressionAE(cfg=None).to(device)
        model.eval()
        # Enable fp16 for speed?
        # model.half()
    except Exception as e:
        print(f"Failed to load DC-AE model: {e}")
        return

    # 2. Define Transforms
    transform = transforms.Compose([
        transforms.Resize(img_size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    # 3. Process Directories
    subdirs = ['train_highres', 'test_highres']

    for subdir in subdirs:
        input_dir = os.path.join(data_root, subdir)
        if not os.path.exists(input_dir):
            continue

        print(f"Processing {subdir} with batch size {batch_size}...")

        # Find all images
        image_files = []
        for root, dirs, files in os.walk(input_dir):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    image_files.append(os.path.join(root, file))

        print(f"Found {len(image_files)} images.")

        if len(image_files) == 0:
            continue

        # Create DataLoader
        dataset = ImageDataset(image_files, transform)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

        for imgs, paths in tqdm(dataloader):
            # Filter errors
            valid_mask = [p != "ERROR" for p in paths]
            if not any(valid_mask): continue

            # Select valid images
            if not all(valid_mask):
                imgs = imgs[valid_mask]
                paths = [p for i, p in enumerate(paths) if valid_mask[i]]

            imgs = imgs.to(device)
            # if using half: imgs = imgs.half()

            with torch.no_grad():
                latents = model.encode(imgs)  # (B, 32, H', W')

            # Save
            latents_np = latents.cpu().numpy()

            for i, img_path in enumerate(paths):
                rel_path = os.path.relpath(img_path, input_dir)
                # Safer extension replacement
                base_name = os.path.splitext(rel_path)[0]
                save_path = os.path.join(output_root, base_name + '.npy')

                os.makedirs(os.path.dirname(save_path), exist_ok=True)
                np.save(save_path, latents_np[i])

    print("Encoding complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Encode images to latents using DC-AE")
    parser.add_argument("--data_root", type=str, required=True, help="Root directory of DeepFashion dataset")
    parser.add_argument("--output_root", type=str, required=True, help="Output directory for latents")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for encoding")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")

    args = parser.parse_args()

    encode_images(args.data_root, args.output_root, batch_size=args.batch_size, device=args.device)
