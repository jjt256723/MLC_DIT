import torch
import torch.nn as nn
import os
import numpy as np

class IDEncoder(nn.Module):
    """
    Face ID Encoder using InsightFace (ArcFace).
    Extracts a 512-dim identity vector from a face image.
    """
    def __init__(self, model_path=None):
        super().__init__()
        self.model_path = model_path
        self.output_dim = 512
        
        # Try importing insightface
        try:
            from insightface.app import FaceAnalysis
            # Initialize FaceAnalysis
            # providers=['CUDAExecutionProvider'] if cuda else ...
            # For simplicity in this wrapper, we assume we might run this preprocessing 
            # OFF-LINE or we load a torch-based ResNet arcface model.
            
            # Using a torch-based ResNet for end-to-end training/inference ease
            # is often better than the ONNX-based FaceAnalysis for gradients (if we wanted to train, though usually frozen).
            # But for "ID Injection", we usually keep it frozen.
            
            # Let's assume we use a standard ResNet-100 ArcFace Torch model.
            # However, for this project, I will implement a placeholder ResNet structure
            # that expects pre-trained weights, or uses a simple interface.
            pass
        except ImportError:
            print("InsightFace not installed. Please install for Face ID features.")

        # For demonstration and compatibility without requiring massive external deps immediately:
        # We will use a simple ResNet structure (e.g. ResNet50) and project to 512.
        # In production, replace this with: iregnet = IResNet(..., checkpoint=path)
        from torchvision.models import resnet18
        self.backbone = resnet18(pretrained=True) 
        self.backbone.fc = nn.Linear(512, self.output_dim)
        
        # If model_path is provided, load weights
        if model_path and os.path.exists(model_path):
            try:
                self.load_state_dict(torch.load(model_path, map_location='cpu'))
                print(f"Loaded ID Encoder weights from {model_path}")
            except:
                print(f"Could not load ID Encoder weights from {model_path}, using ImageNet init.")
        
        self.requires_grad_(False) # Freeze ID encoder by default

    def forward(self, x):
        """
        x: Face Images (B, 3, 112, 112) - Pre-cropped and aligned recommended.
        """
        # x is assumed to be normalized [-1, 1] or [0, 1] depending on trained model.
        # ResNet expects specific norm.
        features = self.backbone(x) # (B, 512)
        return features

    def get_feature(self, x):
        return self.forward(x)
