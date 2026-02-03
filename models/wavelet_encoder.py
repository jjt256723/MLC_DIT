import torch
import torch.nn as nn
import torch.nn.functional as F

class WaveletEncoder(nn.Module):
    def __init__(self, in_channels=9, out_channels=768):
        """
        in_channels: 9 (3 RGB channels * 3 High-Freq components LH, HL, HH)
        out_channels: 768 to match embedding dim
        """
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.relu = nn.SiLU()
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1, stride=2) # 256
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1, stride=2) # 128
        self.conv4 = nn.Conv2d(256, out_channels, kernel_size=3, padding=1, stride=2) # 64
        
        self.norm = nn.GroupNorm(32, out_channels)

    def haar_dwt(self, x):
        """
        Input: (B, 3, H, W)
        Output: (B, 9, H/2, W/2)
        """
        B, C, H, W = x.shape
        if H % 2 != 0: x = F.pad(x, (0, 0, 0, 1), mode='replicate')
        if W % 2 != 0: x = F.pad(x, (0, 1, 0, 0), mode='replicate')
        
        x01 = x[:, :, 0::2, :] / 2
        x02 = x[:, :, 1::2, :] / 2
        x1 = x01[:, :, :, 0::2]
        x2 = x02[:, :, :, 0::2]
        x3 = x01[:, :, :, 1::2]
        x4 = x02[:, :, :, 1::2]
        
        x_HL = -x1 - x2 + x3 + x4
        x_LH = -x1 + x2 - x3 + x4
        x_HH = x1 - x2 - x3 + x4
        
        return torch.cat([x_LH, x_HL, x_HH], dim=1)

    def forward(self, x):
        # x: (B, 3, H, W)
        high_freq = self.haar_dwt(x) # (B, 9, H/2, W/2)
        
        x = self.conv1(high_freq)
        x = self.relu(x)
        x = self.conv2(x) 
        x = self.relu(x)
        x = self.conv3(x) 
        x = self.relu(x)
        x = self.conv4(x) 
        x = self.norm(x)
        
        # Output: (B, 768, H/16, W/16) -> (B, 768, 32, 32) for 512 input
        # Flatten to (B, L, C)
        x = x.flatten(2).transpose(1, 2)
        return x
