import torch.nn as nn
import torch

class PoseGuider(nn.Module):
    def __init__(self, conditioning_channels=3, 
                 block_out_channels=(16, 32, 64, 128, 256), final_out_channels=32):
        super().__init__()
        # Initial conv
        self.conv_in = nn.Conv2d(conditioning_channels, block_out_channels[0], kernel_size=3, padding=1)

        # Downsample blocks (need 5 downsamples for 32x factor)
        # 1152 -> 36 (factor 32) = 2^5
        self.blocks = nn.ModuleList([])
        
        # 1. 16 -> 32 (stride 2)
        self.blocks.append(self._make_block(block_out_channels[0], block_out_channels[1]))
        # 2. 32 -> 64 (stride 2)
        self.blocks.append(self._make_block(block_out_channels[1], block_out_channels[2]))
        # 3. 64 -> 128 (stride 2)
        self.blocks.append(self._make_block(block_out_channels[2], block_out_channels[3]))
        # 4. 128 -> 256 (stride 2)
        self.blocks.append(self._make_block(block_out_channels[3], block_out_channels[4]))
        # 5. 256 -> final_out_channels (stride 2)
        self.blocks.append(nn.Sequential(
            nn.Conv2d(block_out_channels[4], block_out_channels[4], kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(block_out_channels[4], final_out_channels, kernel_size=3, padding=1, stride=2),
            # No ReLU at very end? Or yes? Keep features.
        ))

    def _make_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, stride=2),
            nn.ReLU(),
        )

    def forward(self, conditioning):
        # input: (B, 3, H, W) e.g. 1152x768
        embedding = self.conv_in(conditioning)
        embedding = nn.functional.relu(embedding)

        for block in self.blocks:
            embedding = block(embedding)

        # Output: (B, 32, 36, 24)
        return embedding
