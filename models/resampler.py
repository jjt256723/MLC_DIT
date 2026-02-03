import torch
import torch.nn as nn
import math

# Simple FeedForward
def FeedForward(dim, mult=4):
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, dim * mult),
        nn.GELU(),
        nn.Linear(dim * mult, dim)
    )

class PerceiverAttention(nn.Module):
    def __init__(self, dim, dim_head=64, heads=8):
        super().__init__()
        self.scale = dim_head ** -0.5
        self.heads = heads
        inner_dim = dim_head * heads

        self.norm_media = nn.LayerNorm(dim)
        self.norm_latents = nn.LayerNorm(dim)

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, x, latents):
        """
        x: Media sequence (B, M, C) - Keys/Values
        latents: Latent queries (B, N, C) - Queries
        """
        x = self.norm_media(x)
        latents = self.norm_latents(latents)
        
        b, m, _ = x.shape
        b, n, _ = latents.shape
        
        q = self.to_q(latents).reshape(b, n, self.heads, -1).permute(0, 2, 1, 3)
        k, v = self.to_kv(x).chunk(2, dim=-1)
        k = k.reshape(b, m, self.heads, -1).permute(0, 2, 1, 3)
        v = v.reshape(b, m, self.heads, -1).permute(0, 2, 1, 3)
        
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        attn = attn.softmax(dim=-1)
        
        out = (attn @ v).permute(0, 2, 1, 3).reshape(b, n, -1)
        return self.to_out(out)

class Resampler(nn.Module):
    def __init__(self, dim=768, depth=4, dim_head=64, heads=12, num_queries=64, embedding_dim=768, output_dim=768, ff_mult=4):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, num_queries, dim) / dim**0.5)
        
        self.proj_in = nn.Linear(embedding_dim, dim) if embedding_dim != dim else nn.Identity()
        self.proj_out = nn.Linear(dim, output_dim) if output_dim != dim else nn.Identity()
        
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PerceiverAttention(dim=dim, dim_head=dim_head, heads=heads),
                FeedForward(dim=dim, mult=ff_mult)
            ]))
            
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x):
        # x: (B, L, embedding_dim)
        b = x.shape[0]
        x = self.proj_in(x)
        
        latents = self.latents.repeat(b, 1, 1)
        
        for attn, ff in self.layers:
            latents = attn(x, latents) + latents
            latents = ff(latents) + latents
            
        return self.norm(self.proj_out(latents))
