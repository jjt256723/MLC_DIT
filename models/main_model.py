import torch
import torch.nn as nn
from .dc_ae import DeepCompressionAE
from .dit import DiT
from .wavelet_encoder import WaveletEncoder
from .pose_guider import PoseGuider
from .resampler import Resampler
from .id_encoder import IDEncoder

class MainModel(nn.Module):
    """
    Main integrated model for MLC_New_Arch.
    Features:
    - DC-AE (32-ch)
    - DiT (Cross-Attn)
    - Wavelet Injection (Texture)
    - Pose Guidance (Structure)
    - Face ID Injection (Identity)
    - DINOv2 (Semantic)
    """
    def __init__(self, cfg, load_autoencoder=True):
        super().__init__()

        # 1. Autoencoder (仅在推理时需要，训练时可跳过)
        self.autoencoder = None
        if load_autoencoder:
            self.autoencoder = DeepCompressionAE(cfg)
        self.vae_scale_factor = cfg.model.get('vae_scale_factor', 1.0)

        # 2. Condition Encoders
        # self.wavelet_encoder = WaveletEncoder(in_channels=9, out_channels=768) # Unused
        # Fixed: PoseGuider should output 32 channels to concat with Latents (32)
        self.pose_guider = PoseGuider(conditioning_channels=3, final_out_channels=32)

        # Face ID
        self.id_encoder = IDEncoder(model_path=cfg.paths.get('pretrained_faceid', None))
        self.id_projector = nn.Sequential(
            nn.Linear(512, 768),
            nn.SiLU(),
            nn.Linear(768, 768)
        )

        # DINOv2 (Load from Hub or Path)
        # Check if local weight path is provided and exists
        dino_path = cfg.paths.pretrained_dinov2
        import os
        if os.path.exists(dino_path):
            print(f"Loading local DINOv2 from {dino_path}")
            # DINOv2 usually needs the architecture definition.
            # We can use hub with weights_only=False if supported, or load architecture then state_dict.
            # Fallback for simplicity: Load Hub architecture, then load local weights.
            # Use local repository to avoid internet access
            local_repo = '/disk/disk1/jjt/MLC/dinov2'
            if os.path.exists(local_repo):
                self.dinov2_model = torch.hub.load(local_repo, 'dinov2_vitb14', source='local', pretrained=False)
            else:
                self.dinov2_model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', pretrained=False)

            state_dict = torch.load(dino_path, map_location='cpu')
            self.dinov2_model.load_state_dict(state_dict)
        else:
            print(f"Local DINOv2 not found at {dino_path}, downloading from Hub...")
            self.dinov2_model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', pretrained=True)

        self.dinov2_model.requires_grad_(False)

        # 3. Resampler (Feature Aggregator)
        # Context dim = 768 (all encoders project to this)
        self.resampler = Resampler(
            dim=768,
            depth=4,
            heads=12,
            num_queries=64, # DiT will attend to these 64 tokens
            output_dim=cfg.model.dit.hidden_size # Must match DiT hidden_size
        )

        # 4. Diffusion Transformer
        self.dit = DiT(
            input_size=cfg.model.latent_size,
            patch_size=cfg.model.dit.patch_size,
            in_channels=cfg.model.in_channels,
            hidden_size=cfg.model.dit.hidden_size,
            depth=cfg.model.dit.depth,
            num_heads=cfg.model.dit.num_heads,
            learn_sigma=False
        )

    def forward(self, x, t, pose_img, class_labels=None):
        """
        Placeholder forward. Use forward_dit for explicit control.
        """
        raise NotImplementedError("Call forward_dit for training logic or generate for inference")

    def get_context(self, imgs_src, poses_tgt, imgs_dino=None, face_imgs=None, face_emb=None):
        """
        Compute conditioning context.
        Returns:
            context: (B, S, D) - Soft Guidance (DINO + FaceID)
            pose_feats: (B, C_pose, H, W) - Hard Constraint
        """
        B = imgs_src.shape[0]

        # --- Hard Constraint: Pose ---
        feat_pose = self.pose_guider(poses_tgt) # (B, 32, 36, 24)

        # --- Soft Guidance: DINO + FaceID ---

        # 1. DINO Features
        if imgs_dino is None:
            imgs_dino = torch.nn.functional.interpolate(imgs_src, size=(224, 224), mode='bicubic', antialias=True)

        with torch.no_grad():
            dino_out = self.dinov2_model.get_intermediate_layers(imgs_dino, 1, return_class_token=True)[0]
            feat_dino = torch.cat([dino_out[1].unsqueeze(1), dino_out[0]], dim=1) # (B, 257, 768)

        # 2. Face ID Features
        if face_emb is not None:
            if not hasattr(self, '_logged_face_emb'):
                print(f"DEBUG: Using precomputed face_emb with shape {face_emb.shape}")
                self._logged_face_emb = True
            id_vec = face_emb.squeeze(1)
        else:
            if face_imgs is None:
                face_imgs = torch.nn.functional.interpolate(imgs_src, size=(112, 112), mode='bilinear')
            id_vec = self.id_encoder(face_imgs) # (B, 512)

        id_proj = self.id_projector(id_vec).unsqueeze(1) # (B, 1, 768)

        # 3. Aggregate for Resampler (Soft)
        all_feats = torch.cat([id_proj, feat_dino], dim=1) # (B, N_total, 768)

        # 4. Resample
        context = self.resampler(all_feats) # (B, 64, 1152) - projected to DiT hidden dim

        return context, feat_pose

    def forward_dit(self, noisy_latents, pose_feats, ref_latents, t, context, class_labels=None):
        """
        noisy_latents: (B, 32, H, W)
        pose_feats: (B, 32, H, W)
        ref_latents: (B, 32, H, W) - Reference Source Latents
        """
        # Concat along channel dim (Main Stream)
        x_in = torch.cat([noisy_latents, pose_feats], dim=1) # (B, 64, H, W)

        # Ref Stream input
        x_ref = ref_latents # (B, 32, H, W)

        # Call DiT with correct signature: x, t, context, ref_latents
        return self.dit(x_in, t, context, ref_latents=x_ref)

    @torch.no_grad()
    def generate(self, img_src, pose_tgt, scheduler, num_inference_steps=50, device='cuda'):
        """
        Full generation pipeline.
        img_src: Source Image (B, 3, H, W)
        pose_tgt: Target Pose (B, 3, H, W)
        scheduler: Diffusers Scheduler (e.g. DDIMScheduler)
        """
        # 1. Get Context
        # Note: assuming inference doesn't have precomputed face_emb easily available
        # unless we pass it. For simplicity, this uses fallback extraction (id_encoder)
        # which might be suboptimal if weights are missing.
        # Ideally, pass face_emb if available.
        context, feat_pose = self.get_context(img_src, pose_tgt)

        # 2. Init Latents
        B = img_src.shape[0]
        # Latent Size: 16x16 (from config 512/32), Channels: 32
        # Check autoencoder downsample factor
        H, W = img_src.shape[2], img_src.shape[3]
        f = self.autoencoder.downsample_factor
        h, w = H // f, W // f
        c = self.autoencoder.latent_channels

        latents = torch.randn((B, c, h, w), device=device)

        # Prepare ref latents
        # Resize src to match
        _, latents_src = self.autoencoder(img_src)
        latents_src = latents_src * self.vae_scale_factor

        # 3. Denoising Loop
        scheduler.set_timesteps(num_inference_steps)

        for t in scheduler.timesteps:
            # Predict noise/velocity
            t_input = torch.full((B,), t, device=device, dtype=torch.long)

            model_output = self.forward_dit(latents, feat_pose, latents_src, t_input, context)

            # Slice output (only latents part)
            model_output = model_output[:, :32, :, :]

            # Scheduler Step
            latents = scheduler.step(model_output, t, latents).prev_sample

        # 4. Decode
        # Unscale if we scaled them during training
        latents = latents / self.vae_scale_factor
        images = self.autoencoder.decode(latents)

        return images
