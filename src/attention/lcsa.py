"""
Locality-Constrained Sparse Attention (LCSA)
============================================
From document Section 4.3 — FlashVSR core innovation:

Key ideas:
  1. Window-local attention (8×8 windows) instead of full-image attention
  2. Sparsity: only top-30% scores kept → 70% MAC reduction
  3. INT8 quantization-friendly (sparse softmax doesn't need FP32 precision)

Two backends:
  - THOP_BENCH: full-precision (FlashVSR backend, SparseSageAttention API)
  - BASIC: pure PyTorch (for prototyping / no Triton required)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from blocks.repconv import RepViTBlock


def window_partition_2d(x: torch.Tensor, window_size: int
                     ) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
    """
    Partition [B, H, W, C] tensor into non-overlapping windows.
    Output: [B*num_H*num_W, window_size, window_size, C]
    Also returns (num_H, num_W) for reconstruction.
    """
    B, H, W, C = x.shape
    num_H = H // window_size
    num_W = W // window_size
    x = x.view(B, num_H, window_size, num_W, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    windows = windows.view(B * num_H * num_W, window_size, window_size, C)
    return windows, (num_H, num_W)


def window_reconstruct(windows: torch.Tensor,
                       num_H: int, num_W: int,
                       window_size: int,
                       H: int, W: int, C: int) -> torch.Tensor:
    """Reverse window partition: [B*num_H*num_W, ws, ws, C] → [B, H, W, C]"""
    B = windows.size(0) // (num_H * num_W)
    windows = windows.view(B, num_H, num_W, window_size, window_size, C)
    x = windows.permute(0, 1, 3, 2, 4, 5).contiguous()
    x = x.view(B, H, W, C)
    return x


class LocalityConstrainedSparseAttention(nn.Module):
    """
    LCSA: Window-local sparse attention with top-k sparsification.

    Args:
        dim:            Feature dimension (C)
        window_size:    Attention window size (default 8, per FlashVSR)
        num_heads:      Number of attention heads
        sparsity_ratio: Fraction of attention scores to keep (0.3 = keep top 30%)
        qkv_bias:       Add bias to QKV projections
        attn_drop:      Attention dropout
        proj_drop:      Output projection dropout
        sparse_backend: "basic" (pure PyTorch) or "sparse_sage" (FlashVSR's Triton kernel)
    """
    def __init__(self,
                 dim: int,
                 window_size: int = 8,
                 num_heads: int = 8,
                 sparsity_ratio: float = 0.3,
                 qkv_bias: bool = True,
                 attn_drop: float = 0.,
                 proj_drop: float = 0.,
                 sparse_backend: str = "basic"):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.sparsity_ratio = sparsity_ratio
        self.sparse_backend = sparse_backend
        assert dim % num_heads == 0, "dim must be divisible by num_heads"

        # QKV: dim → 3*dim, split into Q, K, V
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward_basic(self, x: torch.Tensor,
                      mask: Optional[torch.Tensor] = None
                      ) -> torch.Tensor:
        """
        x: [B, H, W, C] in NHWC layout (Conv2d → permute before calling)
        """
        B, H, W, C = x.shape
        ws = self.window_size
        nh = self.num_heads
        hd = self.head_dim  # head_dim

        # Pad H, W to be divisible by window_size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))  # [B, H_pad, W_pad, C]
            H_pad, W_pad = H + pad_h, W + pad_w
        else:
            H_pad, W_pad = H, W

        # QKV: [B, H_pad, W_pad, 3*dim] → [B, H_pad, W_pad, 3, nh, hd]
        qkv = self.qkv(x)                                   # [B, H_pad, W_pad, 3*dim]
        qkv = qkv.reshape(B, H_pad, W_pad, 3, nh, hd)     # [B, H_pad, W_pad, 3, nh, hd]
        qkv = qkv.permute(3, 0, 4, 1, 2, 5)               # [3, B, nh, H_pad, W_pad, hd]
        q, k, v = qkv[0], qkv[1], qkv[2]                   # each [B, nh, H_pad, W_pad, hd]

        # Merge B×nh → B2, then window partition per head
        q = q.reshape(B * nh, H_pad, W_pad, hd)             # [B*nh, H_pad, W_pad, hd]
        k = k.reshape(B * nh, H_pad, W_pad, hd)
        v = v.reshape(B * nh, H_pad, W_pad, hd)

        num_H, num_W = H_pad // ws, W_pad // ws
        total_w = B * nh * num_H * num_W

        def window_qkv(t):
            # t: [B*nh, H_pad, W_pad, hd]
            t = t.reshape(B, nh, num_H, ws, num_W, ws, hd)              # [B, nh, nH, ws, nW, ws, hd]
            t = t.permute(0, 1, 2, 4, 3, 5, 6)                         # [B, nh, nH, nW, ws, ws, hd]
            t = t.reshape(total_w, ws * ws, hd)                          # [B*nh*nw, ws*ws, hd]
            return t

        q_w = window_qkv(q)  # [total_w, ws*ws, hd]
        k_w = window_qkv(k)
        v_w = window_qkv(v)

        # Scaled dot-product
        scale = hd ** -0.5
        attn = torch.matmul(q_w, k_w.transpose(-2, -1)) * scale  # [total_w, ws*ws, ws*ws]

        # Sparse: keep only top-k
        k_keep = max(int(ws * ws * self.sparsity_ratio), 1)
        flat_attn = attn.flatten(2)                                   # [total_w, ws*ws*ws*ws]
        topk_attn, topk_idx = flat_attn.topk(k=k_keep, dim=-1)     # [total_w, ws*ws, k_keep]
        topk_attn = F.softmax(topk_attn, dim=-1)

        # Gather and sparse matmul
        v_sparse = torch.gather(v_w.unsqueeze(1).expand(-1, ws*ws, -1, -1),
                                2, topk_idx.unsqueeze(-1).expand(-1, -1, -1, hd))  # [total_w, ws*ws, k_keep, hd]
        out_w = torch.einsum('bki,bkic->bkc', topk_attn, v_sparse)                              # [total_w, ws*ws, hd]

        # Reshape to [ws, ws, hd]
        out_w = out_w.reshape(total_w, ws, ws, hd)

        # Un-window: [total_w, ws, ws, hd] → [B, nh, nH, nW, ws, ws, hd] → [B, nh, H_pad, W_pad, hd]
        def unwindow_qkv(t):
            t = t.reshape(B, nh, num_H, num_W, ws, ws, hd)          # [B, nh, nH, nW, ws, ws, hd]
            t = t.permute(0, 1, 2, 4, 3, 5, 6)                       # [B, nh, nH, ws, nW, ws, hd]
            t = t.reshape(B, nh, H_pad, W_pad, hd)                    # [B, nh, H_pad, W_pad, hd]
            return t

        out_w = unwindow_qkv(out_w)                                   # [B, nh, H_pad, W_pad, hd]
        out_w = out_w.permute(0, 1, 4, 2, 3).reshape(B * nh, H_pad, W_pad, hd)  # [B*nh, H_pad, W_pad, hd]

        # Crop padding and reshape to B, H, W, C
        out = out_w[:, :H, :W, :] if H_pad != H or W_pad != W else out_w
        out = out.reshape(B, nh, H, W, hd).permute(0, 2, 3, 1, 4).reshape(B, H, W, C)

        out = self.proj(out)
        out = self.proj_drop(out)
        return out

    def forward_sparse_sage(self, x: torch.Tensor,
                             mask: Optional[torch.Tensor] = None
                             ) -> torch.Tensor:
        """FlashVSR's SparseSageAttention backend (Triton kernel)."""
        try:
            from ...models.sparse_sage.core import sparse_sageattn
        except ImportError:
            print("[LCSA] sparse_sage not found, falling back to basic backend")
            return self.forward_basic(x)

        B, H, W, C = x.shape  # NHWC
        qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, nh, H*W, hd]
        q, k, v = qkv[0], qkv[1], qkv[2]

        def to_nhwc(t):
            return t.permute(0, 2, 3, 1).contiguous()

        q, k, v = to_nhwc(q), to_nhwc(k), to_nhwc(v)
        out = sparse_sageattn(q, k, v, tensor_layout="NHWC")
        out = out.reshape(B, H, W, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.sparse_backend == "sparse_sage":
            return self.forward_sparse_sage(x, mask)
        return self.forward_basic(x)

    def flops(self, H: int, W: int) -> int:
        """Theoretical FLOPs for this attention layer."""
        window_area = self.window_size * self.window_size
        num_windows = (H // self.window_size) * (W // self.window_size)
        nh = self.num_heads
        hd = self.head_dim
        # QKV FLOPs
        qkv_flops = 2 * H * W * self.dim * (3 * self.dim)
        # Sparse attention: ws^2 * k_keep * nh * hd per window
        k_keep = int(window_area * self.sparsity_ratio)
        sparse_attn_flops = num_windows * window_area * k_keep * nh * hd * 2
        proj_flops = 2 * H * W * self.dim * self.dim
        return qkv_flops + sparse_attn_flops + proj_flops


class LCSAEncoderBlock(nn.Module):
    """
    Single encoder block: LayerNorm → LCSA → RepViTBlock (MetaBlock + RepConv)
    Input: [B, C, H, W] (Conv2d output)
    Output: [B, C, H, W]
    """
    def __init__(self, dim: int, num_heads: int = 8,
                 window_size: int = 8,
                 sparsity_ratio: float = 0.3,
                 se_reduction: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = LocalityConstrainedSparseAttention(
            dim, window_size=window_size, num_heads=num_heads,
            sparsity_ratio=sparsity_ratio, sparse_backend="basic")

        # RepViT block: MetaBlock (SE) + RepConv (3x3) + Residual
        self.rep_block = RepViTBlock(dim, se_reduction=se_reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # LN + LCSA (NHWC)
        B, C, H, W = x.shape
        x_norm = x.permute(0, 2, 3, 1).contiguous()  # [B, H, W, C]
        x_norm = self.norm1(x_norm)
        attn_out = self.attn(x_norm)                   # [B, H, W, C]
        attn_out = attn_out.permute(0, 3, 1, 2).contiguous()  # [B, C, H, W]
        x = x + attn_out
        
        # RepViT: SE + RepConv + Residual
        x = self.rep_block(x)
        return x
