"""
models/swin_unetr.py — Swin Transformer U-Net for shoreline segmentation
Copernicus Master's in Digital Earth | Samuel Appiah Kubi

Implements Swin-UNETR (Tang et al. 2022) adapted for 2-D coastal remote
sensing segmentation:

  Input:  (B, 12, 512, 512) — 12-channel multi-sensor feature stack
  Output: (B,  1, 512, 512) — shoreline probability map

Architecture:
  Encoder:  Swin Transformer (hierarchical shifted-window self-attention)
  Decoder:  U-Net with transposed convolutions and skip connections
  Loss:     Focal + Dice + Boundary (see losses.py)

References:
  Tang, Y. et al. (2022). Self-supervised Pre-training of Swin Transformers
  for 3D Medical Image Analysis. CVPR.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# ---------------------------------------------------------------------------
# Swin Transformer building blocks
# ---------------------------------------------------------------------------

def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """Partition feature map into non-overlapping windows.

    Args:
        x: (B, H, W, C) tensor.
        window_size: Window size.

    Returns:
        (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return windows.view(-1, window_size, window_size, C)


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    """Reverse window partitioning.

    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size: Window size.
        H: Feature map height.
        W: Feature map width.

    Returns:
        (B, H, W, C)
    """
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)


class WindowAttention(nn.Module):
    """Window-based multi-head self-attention with relative position bias.

    Args:
        dim: Input feature dimension.
        window_size: Window size (Wh, Ww).
        num_heads: Number of attention heads.
        qkv_bias: Add bias to Q, K, V projections.
        attn_drop: Attention dropout rate.
        proj_drop: Output projection dropout rate.
    """

    def __init__(
        self,
        dim: int,
        window_size: int,
        num_heads: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # Relative position bias table
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) ** 2, num_heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

        # Position indices
        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"))  # (2, Wh, Ww)
        coords_flat = torch.flatten(coords, 1)  # (2, Wh*Ww)
        relative_coords = coords_flat[:, :, None] - coords_flat[:, None, :]  # (2, N, N)
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        relative_position_index = relative_coords.sum(-1)  # (N, N)
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        # Add relative position bias
        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(self.window_size ** 2, self.window_size ** 2, -1)
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = self.softmax(attn)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj_drop(self.proj(x))
        return x


class SwinTransformerBlock(nn.Module):
    """One Swin Transformer block with optional cyclic shift.

    Args:
        dim: Feature dimension.
        num_heads: Attention heads.
        window_size: Window size.
        shift_size: Cyclic shift size (0 for W-MSA, window_size//2 for SW-MSA).
        mlp_ratio: MLP hidden dim multiplier.
        drop: Dropout.
        attn_drop: Attention dropout.
        drop_path: Stochastic depth rate.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 7,
        shift_size: int = 0,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(
            dim, window_size=window_size, num_heads=num_heads,
            attn_drop=attn_drop, proj_drop=drop,
        )

        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(drop),
        )

        # Stochastic depth
        if drop_path > 0.0:
            from timm.models.layers import DropPath
            self.drop_path = DropPath(drop_path)
        else:
            self.drop_path = nn.Identity()

    def _compute_attn_mask(self, H: int, W: int, device: torch.device) -> Optional[torch.Tensor]:
        if self.shift_size == 0:
            return None
        img_mask = torch.zeros(1, H, W, 1, device=device)
        h_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        w_slices = (
            slice(0, -self.window_size),
            slice(-self.window_size, -self.shift_size),
            slice(-self.shift_size, None),
        )
        cnt = 0
        for h in h_slices:
            for w in w_slices:
                img_mask[:, h, w, :] = cnt
                cnt += 1
        mask_windows = window_partition(img_mask, self.window_size)
        mask_windows = mask_windows.view(-1, self.window_size ** 2)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        return attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)

    def forward(self, x: torch.Tensor, H: int, W: int) -> torch.Tensor:
        B, L, C = x.shape
        assert L == H * W

        shortcut = x
        x = self.norm1(x).view(B, H, W, C)

        if self.shift_size > 0:
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))

        x_windows = window_partition(x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size ** 2, C)

        attn_mask = self._compute_attn_mask(H, W, x.device)
        attn_out = self.attn(x_windows, mask=attn_mask)
        attn_out = attn_out.view(-1, self.window_size, self.window_size, C)
        x = window_reverse(attn_out, self.window_size, H, W)

        if self.shift_size > 0:
            x = torch.roll(x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))

        x = x.view(B, H * W, C)
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchMerging(nn.Module):
    """Patch merging (downsampling) between Swin stages."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x: torch.Tensor, H: int, W: int) -> Tuple[torch.Tensor, int, int]:
        B, L, C = x.shape
        x = x.view(B, H, W, C)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1)
        x = x.view(B, -1, 4 * C)
        x = self.norm(x)
        return self.reduction(x), H // 2, W // 2


class SwinEncoder(nn.Module):
    """Hierarchical Swin Transformer encoder (4 stages)."""

    def __init__(
        self,
        in_channels: int = 12,
        embed_dim: int = 96,
        depths: List[int] = (2, 2, 6, 2),
        num_heads: List[int] = (3, 6, 12, 24),
        window_size: int = 7,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.patch_embed = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, kernel_size=4, stride=4),
            nn.LayerNorm([embed_dim, 1, 1]),  # per-channel; applied after reshape
        )
        # Correct: use a simple linear patch embedding
        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=4, stride=4)
        self.patch_norm = nn.LayerNorm(embed_dim)
        self.pos_drop = nn.Dropout(drop_rate)

        # Stochastic depth schedule
        total_depth = sum(depths)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, total_depth)]
        depth_offset = 0

        self.stages = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        dim = embed_dim

        for stage_idx, (depth, heads) in enumerate(zip(depths, num_heads)):
            blocks = nn.ModuleList()
            for i in range(depth):
                shift = 0 if (i % 2 == 0) else window_size // 2
                blocks.append(SwinTransformerBlock(
                    dim=dim,
                    num_heads=heads,
                    window_size=window_size,
                    shift_size=shift,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[depth_offset + i],
                ))
            self.stages.append(blocks)
            depth_offset += depth

            if stage_idx < len(depths) - 1:
                self.downsamplers.append(PatchMerging(dim))
                dim *= 2
            else:
                self.downsamplers.append(None)

        self.norm = nn.LayerNorm(dim)
        self.num_features = dim

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Forward pass returning multi-scale feature maps.

        Args:
            x: (B, C, H, W) input.

        Returns:
            List of feature tensors at each stage resolution.
        """
        B, C, H, W = x.shape
        x = self.patch_embed(x)  # (B, embed_dim, H/4, W/4)
        Hp, Wp = x.shape[2], x.shape[3]
        x = x.flatten(2).transpose(1, 2)  # (B, Hp*Wp, embed_dim)
        x = self.patch_norm(x)
        x = self.pos_drop(x)

        skip_features = []
        cur_H, cur_W = Hp, Wp

        for stage_idx, (blocks, downsampler) in enumerate(zip(self.stages, self.downsamplers)):
            for blk in blocks:
                x = blk(x, cur_H, cur_W)

            feat = x.view(B, cur_H, cur_W, -1).permute(0, 3, 1, 2)
            skip_features.append(feat)

            if downsampler is not None:
                x, cur_H, cur_W = downsampler(x, cur_H, cur_W)

        return skip_features


# ---------------------------------------------------------------------------
# U-Net Decoder
# ---------------------------------------------------------------------------

class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SwinUNETR(nn.Module):
    """Swin-UNETR for coastal shoreline segmentation.

    Args:
        in_channels: Number of input feature channels (default 12).
        out_channels: Number of output classes (default 1 for binary).
        img_size: Input spatial size (must be divisible by 32).
        embed_dim: Swin embedding dimension.
        depths: Swin stage depths.
        num_heads: Attention heads per stage.
        window_size: Swin window size.
        drop_rate: Dropout rate.
        attn_drop_rate: Attention dropout rate.
        drop_path_rate: Stochastic depth rate.
    """

    def __init__(
        self,
        in_channels: int = 12,
        out_channels: int = 1,
        img_size: int = 512,
        embed_dim: int = 96,
        depths: List[int] = (2, 2, 6, 2),
        num_heads: List[int] = (3, 6, 12, 24),
        window_size: int = 7,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.encoder = SwinEncoder(
            in_channels=in_channels,
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
        )

        # Decoder channel sizes (reverse order of encoder stages)
        # After patch embedding: (img/4, embed_dim)
        # After 3 merges: embed_dim * (1, 2, 4, 8)
        ch = [embed_dim, embed_dim * 2, embed_dim * 4, embed_dim * 8]

        # Decoder: bottleneck → up × 3 → final upsample × 4 to match input
        self.up4 = nn.ConvTranspose2d(ch[3], ch[2], kernel_size=2, stride=2)
        self.dec4 = ConvBlock(ch[2] + ch[2], ch[2])

        self.up3 = nn.ConvTranspose2d(ch[2], ch[1], kernel_size=2, stride=2)
        self.dec3 = ConvBlock(ch[1] + ch[1], ch[1])

        self.up2 = nn.ConvTranspose2d(ch[1], ch[0], kernel_size=2, stride=2)
        self.dec2 = ConvBlock(ch[0] + ch[0], ch[0])

        # Final upsample ×4 (patch size) back to input resolution
        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(ch[0], ch[0] // 2, kernel_size=2, stride=2),
            nn.GELU(),
            nn.ConvTranspose2d(ch[0] // 2, ch[0] // 4, kernel_size=2, stride=2),
            nn.GELU(),
        )
        self.head = nn.Conv2d(ch[0] // 4, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (B, in_channels, H, W) float tensor.

        Returns:
            (B, out_channels, H, W) logits.
        """
        # Encoder: get 4 skip feature maps
        skips = self.encoder(x)
        # skips[0]: (B, C0, H/4, W/4) — finest
        # skips[3]: (B, C3, H/32, W/32) — coarsest

        s0, s1, s2, s3 = skips  # finest → coarsest

        # Decoder
        d4 = self.up4(s3)
        d4 = self.dec4(torch.cat([d4, s2], dim=1))

        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, s1], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, s0], dim=1))

        out = self.final_up(d2)
        out = self.head(out)

        # Ensure output matches input spatial resolution
        if out.shape[-2:] != x.shape[-2:]:
            out = F.interpolate(out, size=x.shape[-2:], mode="bilinear", align_corners=False)

        return out

    # ------------------------------------------------------------------
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Run forward pass and apply sigmoid.

        Args:
            x: Input tensor.

        Returns:
            Probability map in [0, 1].
        """
        with torch.no_grad():
            logits = self.forward(x)
        return torch.sigmoid(logits)


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def build_swin_unetr(cfg: Any) -> SwinUNETR:
    """Instantiate Swin-UNETR from configuration.

    Args:
        cfg: Project configuration (uses ``cfg.model`` section).

    Returns:
        Initialised :class:`SwinUNETR`.
    """
    from typing import Any as _Any
    return SwinUNETR(
        in_channels=cfg.model.in_channels,
        out_channels=cfg.model.out_channels,
        img_size=cfg.model.img_size,
        embed_dim=cfg.model.embed_dim,
        depths=list(cfg.model.depths),
        num_heads=list(cfg.model.num_heads),
        window_size=cfg.model.window_size,
        drop_rate=cfg.model.drop_rate,
        attn_drop_rate=cfg.model.attn_drop_rate,
        drop_path_rate=cfg.model.drop_path_rate,
    )
