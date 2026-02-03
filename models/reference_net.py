import torch
import torch.nn as nn
import torch.nn.functional as F

class HaarDWT(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        """
        Input: (B, C, H, W)
        Output: 
            LL: (B, C, H/2, W/2)
            HF: (B, 3C, H/2, W/2) - Concatenated LH, HL, HH
        """
        B, C, H, W = x.shape
        # Pad if needed
        if H % 2 != 0: x = F.pad(x, (0, 0, 0, 1), mode='replicate')
        if W % 2 != 0: x = F.pad(x, (0, 1, 0, 0), mode='replicate')
        
        # Slicing
        # 0::2 = even indices, 1::2 = odd indices
        x_even_h = x[:, :, 0::2, :]
        x_odd_h = x[:, :, 1::2, :]
        
        x_LL = x_even_h[:, :, :, 0::2] + x_even_h[:, :, :, 1::2] + x_odd_h[:, :, :, 0::2] + x_odd_h[:, :, :, 1::2]
        # Normalize? Usually /2 or /4 depending on implementation. 
        # WaveletEncoder uses /2 for average. Let's start with /4 for true avg or match previous.
        # User said "Wavelet integrated...".
        # Let's standardize: LL = (x1+x2+x3+x4)/4
        x_LL = x_LL / 4.0

        # High Freqs
        # Precompute terms
        # x00 = x_even_h[:,:,:,0::2]
        # x01 = x_even_h[:,:,:,1::2]
        # x10 = x_odd_h[:,:,:,0::2]
        # x11 = x_odd_h[:,:,:,1::2]
        
        # Standard Haar:
        # LL = (TL + TR + BL + BR) / 2  (if /2)
        # LH = (TL + TR - BL - BR) / 2  (Vertical diff)
        # HL = (TL - TR + BL - BR) / 2  (Horizontal diff)
        # HH = (TL - TR - BL + BR) / 2  (Diagonal diff)
        
        # Let's implementation explicitly
        x00 = x_even_h[:, :, :, 0::2]
        x01 = x_even_h[:, :, :, 1::2]
        x10 = x_odd_h[:, :, :, 0::2]
        x11 = x_odd_h[:, :, :, 1::2]
        
        x_LL = (x00 + x01 + x10 + x11) / 4.0
        x_LH = (x00 + x01 - x10 - x11) / 4.0 # Vertical Detail
        x_HL = (x00 - x01 + x10 - x11) / 4.0 # Horizontal Detail
        x_HH = (x00 - x01 - x10 + x11) / 4.0 # Diagonal Detail
        
        x_HF = torch.cat([x_LH, x_HL, x_HH], dim=1) # (B, 3C, H/2, W/2)
        
        return x_LL, x_HF

class TextureCrossAttention(nn.Module):
    def __init__(self, dim, context_dim=None, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        
        if context_dim is None:
            context_dim = dim

        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(context_dim, dim * 2, bias=qkv_bias) # Project External HF features to Internal Dim
        
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, context):
        """
        x: (B, N, C) - Main Stream features
        context: (B, M, C_ctx) - Reference High Freq features
        """
        B, N, C = x.shape
        _, M, _ = context.shape
        
        q = self.q(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        
        kv = self.kv(context).reshape(B, M, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x
