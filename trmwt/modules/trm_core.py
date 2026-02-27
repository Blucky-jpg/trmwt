from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Literal, Optional


class MLPMixer(nn.Module):
    """
    MLP-Mixer block for token and channel mixing.

    An alternative to self-attention that uses two MLPs:
    - Token mixer: Mixes information across sequence positions
    - Channel mixer: Mixes information across feature channels

    More efficient than attention for short sequences (< 256 tokens).

    Args:
        embed_dim: Dimension of input/output features
        seq_len: Length of the sequence (for token mixing)
        expansion_factor: Hidden dimension multiplier for channel mixing
        dropout: Dropout rate

    Shape:
        - Input: [B, L, D]
        - Output: [B, L, D]
    """

    def __init__(
        self,
        embed_dim: int,
        seq_len: int,
        expansion_factor: float = 4.0,
        dropout: float = 0.1,
    ):
        super().__init__()
        hidden_dim = int(embed_dim * expansion_factor)
        token_hidden = int(seq_len * expansion_factor)

        self.norm1 = nn.LayerNorm(embed_dim)
        self.token_mixer = nn.Sequential(
            nn.Linear(seq_len, token_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(token_hidden, seq_len),
            nn.Dropout(dropout),
        )

        self.norm2 = nn.LayerNorm(embed_dim)
        self.channel_mixer = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, z: Tensor) -> Tensor:
        # Token mixing: transpose to (B, D, L) to mix across sequence
        z_norm = self.norm1(z)
        z_token = self.token_mixer(z_norm.transpose(1, 2)).transpose(1, 2)
        z = z + z_token

        # Channel mixing: operates on (B, L, D) directly
        z = z + self.channel_mixer(self.norm2(z))
        return z


class SelfAttentionBlock(nn.Module):
    """
    Standard transformer self-attention block with pre-norm architecture.

    Consists of:
    - Multi-head self-attention with residual connection
    - Feed-forward MLP with residual connection

    Args:
        embed_dim: Dimension of input/output features
        num_heads: Number of attention heads
        dropout: Dropout rate for attention and MLP

    Shape:
        - Input: [B, L, D]
        - Output: [B, L, D]
    """

    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attention = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.attn_dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(approximate="tanh"),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, z: Tensor) -> Tensor:
        z_normed = self.norm1(z)
        # OPTIMIZATION: need_weights=False avoids computing attention weights we don't use
        attn_out = self.attention(z_normed, z_normed, z_normed, need_weights=False)[0]
        z = z + self.attn_dropout(attn_out)
        z = z + self.mlp(self.norm2(z))
        return z


class TRMCore(nn.Module):
    """
    Core transformation module for the TRMWT model.

    Processes the hidden state through multiple layers while continuously
    re-injecting the original input context. This maintains connection
    to the puzzle constraints throughout processing.

    Architecture:
        1. Embed original input x
        2. Project and add to current state z
        3. Apply mixer or attention layers
        4. Normalize the DELTA (change), not the full state
        5. Apply controlled update: z_out = z_in + normalized_delta

    Delta Normalization:
        The output_norm normalizes only the change (delta = h - z_in), not
        the full output. This preserves frozen positions from WaddingtonFreezer
        while controlling update magnitude. Without this, LayerNorm would
        rescale everything each iteration, fighting the freezer.

    Supports two core types:
        - "mixer": MLPMixer blocks (efficient for short sequences)
        - "attention": Self-attention blocks (scales better for long sequences)
        - "auto": Automatically select based on sequence length

    Args:
        embed_dim: Dimension of the hidden state
        seq_len: Length of the sequence (max_grid_size²)
        num_heads: Number of attention heads (if using attention)
        num_layers: Number of transformer/mixer layers
        core_type: "attention", "mixer", or "auto"
        dropout: Dropout rate
        num_classes: Number of possible input values for re-injection embedding

    Shape:
        - z: [B, D, L] - current hidden state
        - x_original: [B, 1, H, W] - original input grid
        - Output: [B, D, L] - transformed hidden state
    """

    def __init__(
        self,
        embed_dim: int,
        seq_len: int,
        num_heads: int = 8,
        num_layers: int = 2,
        core_type: Literal["attention", "mixer", "auto"] = "auto",
        dropout: float = 0.1,
        num_classes: int = 10,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.seq_len = seq_len
        self.num_layers = num_layers

        # Validate core_type
        valid_types = {"attention", "mixer", "auto"}
        if core_type not in valid_types:
            raise ValueError(f"core_type must be one of {valid_types}, got {core_type}")

        if core_type == "auto":
            core_type = "attention" if seq_len > 256 else "mixer"

        self.core_type = core_type
        self.layers = nn.ModuleList()

        for _ in range(num_layers):
            if core_type == "attention":
                self.layers.append(SelfAttentionBlock(embed_dim, num_heads, dropout))
            else:
                self.layers.append(MLPMixer(embed_dim, seq_len, dropout=dropout))

        self.input_proj = nn.Linear(embed_dim, embed_dim)
        self.output_norm = nn.LayerNorm(embed_dim, elementwise_affine=False)

        # OPTIMIZATION: Learnable LayerScale for delta
        self.delta_scale = nn.Parameter(torch.ones(embed_dim) * 1e-2)

        # OPTIMIZATION: Learnable reinjection strength
        self.x_gate = nn.Parameter(torch.tensor(1.0))

        # Original input re-injection embedding
        self.x_embed = nn.Embedding(num_classes, embed_dim)

    def precompute_x_proj(self, x_original: Tensor) -> Tensor:
        """
        Precompute the input projection for caching.

        Call this once before processing multiple steps with the same input.
        This avoids recomputing x_embed -> input_proj on every forward pass.

        Args:
            x_original: Original input grid [B, 1, H, W]

        Returns:
            Precomputed projection [B, L, D]
        """
        assert x_original.ndim == 4 and x_original.shape[1] == 1, (
            f"Expected [B, 1, H, W], got {x_original.shape}"
        )
        assert x_original.shape[2] * x_original.shape[3] == self.seq_len, (
            f"H*W must equal seq_len={self.seq_len}"
        )

        B = x_original.shape[0]
        # OPTIMIZATION: use reshape instead of view (safer for non-contiguous)
        x_flat = x_original.reshape(B, -1).long()  # [B, L]
        x_feat = self.x_embed(x_flat)  # [B, L, D]
        x_proj = self.input_proj(x_feat)  # [B, L, D]
        return x_proj

    def forward(
        self,
        z: Tensor,
        x_original: Optional[Tensor] = None,
        x_proj: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Transform the hidden state while re-injecting original input context.

        Args:
            z: Current hidden state [B, D, L]
            x_original: Original input grid [B, 1, H, W] (used if x_proj is None)
            x_proj: Precomputed input projection [B, L, D] (optional, for caching)

        Returns:
            Transformed hidden state [B, D, L]
        """
        # z: [B, D, L]
        B, D, L = z.shape

        # OPTIMIZATION: Use precomputed x_proj if available, otherwise compute
        if x_proj is None:
            if x_original is None:
                raise ValueError("Provide either x_original or x_proj")
            # OPTIMIZATION: use reshape instead of view (safer)
            x_flat = x_original.reshape(B, -1).long()  # [B, L]
            x_feat = self.x_embed(x_flat)  # [B, L, D]
            x_proj = self.input_proj(x_feat)  # [B, L, D]

        # OPTIMIZATION: use transpose instead of permute (cleaner for 2D swap)
        z_in = z.transpose(1, 2).contiguous()  # [B, L, D]

        # OPTIMIZATION: Learnable gate for reinjection strength (softplus constrained >= 0)
        h = z_in + F.softplus(self.x_gate) * x_proj  # [B, L, D]

        for layer in self.layers:
            h = layer(h)

        # Normalize the DELTA, not the full state.
        # This preserves frozen positions (WaddingtonFreezer) while controlling
        # update magnitude. Soft clipping normalizes only large magnitudes
        # without inflating small noise to match signal.
        delta = h - z_in  # [B, L, D] - what the layers changed
        delta = self.output_norm(delta)  # center at 0, no bias corruption
        delta_norm = delta.norm(dim=-1, keepdim=True).clamp(min=1.0)
        delta = delta / delta_norm * self.delta_scale

        z_out = z_in + delta  # apply controlled update (z_in appears once)

        return z_out.transpose(1, 2)  # [B, D, L]
