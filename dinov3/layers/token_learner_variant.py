from typing import Optional, Literal
import torch
from torch import nn
import torch.nn.functional as F

Mode = Literal['none', 'cross_attn', 'multihead', 'residual', 'cls_refine']

def _ensure_patches(x: torch.Tensor):
    if x.dim() == 3 and x.size(1) > 1:
        cls = x[:, :1, :]
        patches = x[:, 1:, :]
    elif x.dim() == 3 and x.size(1) <= 1:
        cls = x[:, :1, :]
        patches = x[:, 1:, :]
    else:
        raise ValueError("Input tensor must be (B,1+N,C)")
    return cls, patches


class BaseTokenLearner(nn.Module):
    def __init__(self, in_channels: int, num_tokens: int = 2, dropout: float = 0.0):
        super().__init__()
        self.in_channels = in_channels
        self.num_tokens = num_tokens
        self.dropout = nn.Dropout(dropout)
        self.temperature = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return (B, 1+K, C) -- CLS followed by K tokens"""
        raise NotImplementedError


class CrossAttentionTokenLearner(BaseTokenLearner):
    def __init__(self, in_channels: int, num_tokens: int = 2, hidden_dim: Optional[int] = None, dropout: float = 0.0):
        super().__init__(in_channels, num_tokens, dropout)
        hidden_dim = hidden_dim or in_channels

        self.queries = nn.Parameter(torch.randn(num_tokens, hidden_dim) * 0.02)

        self.to_k = nn.Linear(in_channels, hidden_dim, bias=False)
        self.to_v = nn.Linear(in_channels, in_channels, bias=False)

        self.out_proj = nn.Sequential(
            nn.LayerNorm(in_channels),
            nn.Linear(in_channels, in_channels)
        )

        self.gate_proj = nn.Linear(in_channels * 2, num_tokens)

        self.temperature = nn.Parameter(torch.tensor(1.0))
        self.scale = hidden_dim ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cls, patches = _ensure_patches(x)
        B, N, C = patches.shape

        k = self.to_k(patches)  # (B,N,H)
        v = self.to_v(patches)  # (B,N,C)

        q = self.queries.unsqueeze(0).expand(B, -1, -1)  # (B,K,H)

        attn_logits = (torch.einsum('bkh,bnh->bkn', q, k) * self.scale) / self.temperature.clamp(min=0.1)

        attn = torch.softmax(attn_logits, dim=-1)
        attn = self.dropout(attn)

        tokens = torch.einsum('bkn,bnc->bkc', attn, v)

        tokens = self.out_proj(tokens)

        #return torch.cat([cls, tokens], dim=1)
        #return torch.cat([cls, tokens], dim=1), attn
        return torch.cat([cls, tokens], dim=1), attn, tokens



class ResidualTokenLearner(BaseTokenLearner):
    def __init__(self, in_channels: int, num_tokens: int = 2, base: Optional[BaseTokenLearner] = None, dropout: float = 0.0, gating: bool = False):
        super().__init__(in_channels, num_tokens, dropout)
        self.base = base or CrossAttentionTokenLearner(in_channels, num_tokens, dropout=dropout)
        self.alpha = nn.Parameter(torch.tensor(0.5)) 

        self.gate_proj = nn.Linear(in_channels * 2, num_tokens)
        self.gate_dropout = nn.Dropout(dropout)
        self.gating = gating

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cls, patches = _ensure_patches(x)
        B, N, C = patches.shape

        # base_out = self.base(torch.cat([cls, patches], dim=1)) 
        base_out, base_attn, tokens = self.base(torch.cat([cls, patches], dim=1))

        global_mean = patches.mean(dim=1, keepdim=True)   
        residual = (self.alpha * global_mean).expand(-1, self.num_tokens, -1)
        tokens = tokens + residual

        if self.gating:
            with open("gating.txt", "w") as f:
                f.write("Gating")
            cls_feat = cls.squeeze(1)      
            global_feat = patches.mean(dim=1)   

            gate_input = torch.cat([cls_feat, global_feat], dim=-1)  
            gate = torch.sigmoid(self.gate_proj(gate_input))     
            gate = self.gate_dropout(gate)

            tokens = tokens * gate.unsqueeze(-1) 

        tokens = F.layer_norm(tokens, tokens.shape[-1:])

        #return torch.cat([cls, tokens], dim=1), base_attn
        return base_out, base_attn, tokens

class TokenLearnerVariant(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_tokens: int = 2,
        mode: str = 'none',
        module_kwargs: Optional[dict] = None,  
    ):
        super().__init__()
        self.mode = mode
        module_kwargs = module_kwargs or {}
        self.num_tokens = num_tokens

        assert mode in [
            'none',
            'cross_attn',
            'multihead',
            'residual',
            'cls_refine',
            'residual_cls_refine'
        ], f"Unknown TokenLearner mode: {mode}"

        if mode == 'none':
            self.module = None
        elif mode == 'cross_attn':
            self.module = CrossAttentionTokenLearner(in_channels, num_tokens, **module_kwargs)
        elif mode == 'residual':
            base = module_kwargs.pop("base", None)
            self.module = ResidualTokenLearner(in_channels, num_tokens, base=base, **module_kwargs)

    def forward(self, x: torch.Tensor):
        if self.module is None:
            return x, None, None
        return self.module(x)


