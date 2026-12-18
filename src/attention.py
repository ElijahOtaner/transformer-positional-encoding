"""Causal self-attention with four ways of injecting position.

learned : position table added to the token embedding (handled in model.py)
rope    : rotate q and k by position-dependent angles (here)
alibi   : subtract m_h * (i - j) from the score (here)
nope    : nothing; position is only implicit through the causal mask

The score is s_ij = q_i . k_j / sqrt(d_k) (+ ALiBi term), softmax over j <= i.
F.scaled_dot_product_attention applies the 1/sqrt(d_k) scale to q.k only and then
ADDS attn_mask, so the ALiBi bias is not scaled, matching the spec.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def alibi_slopes(n_heads):
    """m_h = 2^(-8h/H), h = 1..H. For H=4: 1/4, 1/16, 1/64, 1/256."""
    return torch.tensor([2.0 ** (-8.0 * (h + 1) / n_heads) for h in range(n_heads)])


def alibi_bias(T, slopes):
    """(H, T, T) additive bias: -m_h (i - j) for j <= i, -inf for j > i (causal mask)."""
    i = torch.arange(T, device=slopes.device)[:, None]
    j = torch.arange(T, device=slopes.device)[None, :]
    bias = -slopes[:, None, None] * (i - j).float()[None]
    return bias.masked_fill((j > i)[None], float("-inf"))


def permuted_bias(T, slopes, perm):
    """EXPLORATORY (v3). (H, T, T) additive bias -m_h * perm[h, i - j] for j <= i, -inf for j > i.
    perm[h] is a permutation of 0 .. L-1 with L >= T. With perm[h] = 0 .. L-1 this IS alibi_bias.
    In the last row (i = T-1 = L-1) the bias takes exactly ALiBi's values -m_h * {0, ..., L-1},
    assigned to the keys in a scrambled order: same size, no recency."""
    i = torch.arange(T, device=slopes.device)[:, None]
    j = torch.arange(T, device=slopes.device)[None, :]
    delta = (i - j).clamp(min=0)                      # distance back; the upper triangle is masked below
    bias = -slopes[:, None, None] * perm[:, delta].float()
    return bias.masked_fill((j > i)[None], float("-inf"))


def rope_cos_sin(T, d_head, device, base=10000.0):
    """cos, sin of angle (position * theta_k), shape (T, d_head/2).
    theta_k = base^(-2k/d_head), k = 0 .. d_head/2 - 1."""
    k = torch.arange(d_head // 2, device=device).float()
    theta = base ** (-2.0 * k / d_head)
    ang = torch.arange(T, device=device).float()[:, None] * theta[None, :]
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """x: (B, H, T, d_head). Half-split pairing: dim i is rotated with dim i + d_head/2."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model=128, n_heads=4):
        super().__init__()
        assert d_model % n_heads == 0
        self.H, self.dh = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)   # fused W_q, W_k, W_v (same params as three separate)
        self.out = nn.Linear(d_model, d_model)        # W_o

    def forward(self, x, rope=None, bias=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (t.view(B, T, self.H, self.dh).transpose(1, 2) for t in (q, k, v))  # (B, H, T, dh)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        if bias is not None:                          # ALiBi: bias already contains the causal -inf
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[None])
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, D)        # concatenate heads
        return self.out(y)
