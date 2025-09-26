import torch
from torch import nn, Tensor
from typing import Optional

class TokenLearner(nn.Module):
    """
    Conv-based TokenLearner.
    Input: patch tensor of shape (B, H, W, C)
    Output: tokens of shape (B, S, C)
    """
    def __init__(self, in_channels: int, num_tokens: int, conv_layers: int = 4, hidden_channels: Optional[int] = None):
        super().__init__()
        if hidden_channels is None:
            hidden_channels = in_channels
        layers = []
        # conv expects channels-first, so we'll permute when calling
        layers.append(nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1))
        layers.append(nn.GELU())
        for _ in range(conv_layers - 2):
            layers.append(nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1))
            layers.append(nn.GELU())
        layers.append(nn.Conv2d(hidden_channels, num_tokens, kernel_size=3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor, masks: Optional[Tensor] = None) -> Tensor:
        # x: (B, H, W, C) -> convert to (B, C, H, W)
        B, H, W, C = x.shape
        x_ch_first = x.permute(0, 3, 1, 2)  # (B, C, H, W)
        # Optionally mask out some spatial locations by replacing with mask_token externally before call.
        attn = self.net(x_ch_first)  # (B, S, H, W)
        attn = torch.sigmoid(attn)   # (B, S, H, W) in (0,1)
        # Weighted pooling: tokens[b, s, c] = mean_{h,w} attn[b,s,h,w] * x_ch_first[b,c,h,w]
        # Expand dims to multiply
        attn_exp = attn.unsqueeze(2)          # (B, S, 1, H, W)
        x_exp = x_ch_first.unsqueeze(1)       # (B, 1, C, H, W)
        weighted = attn_exp * x_exp           # (B, S, C, H, W)
        tokens = weighted.mean(dim=(-2, -1))  # (B, S, C)
        return tokens  # (B, S, C)

