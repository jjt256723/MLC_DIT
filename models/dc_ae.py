import torch
import torch.nn as nn
import sys
import os
from safetensors.torch import load_file

# Add Sana project path to import DC-AE
sys.path.append("/disk/disk1/jjt/Sana")
try:
    from diffusion.model.dc_ae.efficientvit.models.efficientvit.dc_ae import dc_ae_f32c32, DCAE
except ImportError:
    print("Could not import DC-AE from Sana project. Check path.")

class DeepCompressionAE(nn.Module):
    """
    Wrapper for Deep Compression Autoencoder (DC-AE).
    Wraps EfficientViT-based DC-AE (f32, c32).
    """
    def __init__(self, cfg):
        super().__init__()

        # Model Config
        # We hardcode loading dc_ae_f32c32 based on the weights provided
        print("Initializing DC-AE (f32c32)...")

        weights_path = "/disk/disk1/jjt/models/dcae/model.safetensors"
        model_name = "dc-ae-f32c32-sana-1.0"

        # Get config
        dc_ae_cfg = dc_ae_f32c32(model_name, weights_path)
        # Disable auto-loading in DCAE init (it uses torch.load which fails on safetensors)
        dc_ae_cfg.pretrained_path = None

        # Instantiate model
        self.vae = DCAE(dc_ae_cfg)

        # Load Weights
        if os.path.exists(weights_path):
            print(f"Loading DC-AE weights from {weights_path}")
            state_dict = load_file(weights_path)
            self.vae.load_state_dict(state_dict)
        else:
            print(f"WARNING: DC-AE weights not found at {weights_path}")

        self.vae.requires_grad_(False)

        # Latent dimension config
        self.latent_channels = 32
        self.downsample_factor = 32

    def encode(self, x):
        """
        Encode image to latent representation.
        x: (B, 3, H, W)
        Returns: (B, 32, H//32, W//32)
        """
        # DC-AE encode returns latents directly (no distribution)
        return self.vae.encode(x)

    def decode(self, z):
        """
        Decode latent to image.
        z: (B, 32, H', W')
        Returns: (B, 3, H, W)
        """
        return self.vae.decode(z)

    def forward(self, x):
        latents = self.encode(x)
        dec = self.decode(latents)
        return dec, latents
