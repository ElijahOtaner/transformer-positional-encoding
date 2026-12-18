"""Decoder-only transformer, pre-LN, 2 blocks. Only how position enters differs."""
import torch
import torch.nn as nn

from src.attention import CausalSelfAttention, alibi_slopes, alibi_bias, permuted_bias, rope_cos_sin

MECHANISMS = ("learned", "rope", "alibi", "nope")
# EXPLORATORY, diagnostic only, not preregistered. The ALiBi bias in one block only, on top of
#   RoPE in both blocks : rope_alibi1 -> block 1, rope_alibi2 -> block 2
#   no other position   : alibi_b1    -> block 1 (= ALiBi with block 2's bias removed)
#                         alibi_b2    -> block 2 (= ALiBi with block 1's bias removed)
#   v3 control          : alibi_b1_perm2 -> ALiBi in block 1; in block 2 the same bias values with the
#                         distances scrambled by a fixed random permutation per head (no recency)
# Kept out of MECHANISMS so run_all, the pilot and their tests are untouched.
EXPLORATORY_MECHANISMS = ("rope_alibi1", "rope_alibi2", "alibi_b1", "alibi_b2", "alibi_b1_perm2")
PERM_SEED_OFFSET = 70_000   # v3: the permutations come from their own generator, seeded 70,000 + run seed
ROPE_MECHANISMS = ("rope", "rope_alibi1", "rope_alibi2")
HYBRID_BIAS_BLOCK = {"rope_alibi1": 0, "rope_alibi2": 1, "alibi_b1": 0, "alibi_b2": 1}   # 0-based index of the block that gets the bias

class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x, rope=None, bias=None):
        x = x + self.attn(self.ln1(x), rope, bias)    # x <- x + Attn(LN(x))
        x = x + self.ffn(self.ln2(x))                 # x <- x + FFN(LN(x))
        return x


class TinyLM(nn.Module):
    def __init__(self, mechanism, vocab=161, d_model=128, n_heads=4, d_ff=512,
                 n_layers=2, max_len=256, perm_seed=None):
        super().__init__()
        assert mechanism in MECHANISMS + EXPLORATORY_MECHANISMS
        self.mechanism, self.max_len, self.dh = mechanism, max_len, d_model // n_heads
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(max_len, d_model) if mechanism == "learned" else None
        self.blocks = nn.ModuleList(Block(d_model, n_heads, d_ff) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab)         # untied output layer
        self.register_buffer("slopes", alibi_slopes(n_heads), persistent=False)
        self.apply(self._init)
        if mechanism == "alibi_b1_perm2":
            # EXPLORATORY v3. Drawn from a private generator, so the global RNG (and with it the weight
            # init above and anything after) is untouched: same seed -> same initial weights as alibi.
            if perm_seed is None:
                raise ValueError("alibi_b1_perm2 needs perm_seed (train.py passes PERM_SEED_OFFSET + seed)")
            if n_layers != 2:
                raise ValueError("alibi_b1_perm2 is defined for 2 blocks")
            g = torch.Generator().manual_seed(perm_seed)
            perm = torch.stack([torch.randperm(max_len, generator=g) for _ in range(n_heads)])
            self.register_buffer("perm", perm)      # persistent: saved in every checkpoint

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """x: (B, T) token ids -> logits (B, T, vocab). The loss uses the last position only."""
        B, T = x.shape
        h = self.tok(x)
        if self.mechanism == "learned":
            if T > self.max_len:
                raise ValueError(f"learned absolute is undefined beyond position {self.max_len - 1}")
            h = h + self.pos(torch.arange(T, device=x.device))
        rope, biases = self.position_terms(T, x.device)
        for blk, bias in zip(self.blocks, biases):
            h = blk(h, rope, bias)
        return self.head(self.ln_f(h))

    def position_terms(self, T, device):
        """RoPE (cos, sin) or None, and one ALiBi bias (or None) per block."""
        rope = rope_cos_sin(T, self.dh, device) if self.mechanism in ROPE_MECHANISMS else None
        if self.mechanism == "alibi":
            biases = [alibi_bias(T, self.slopes)] * len(self.blocks)
        elif self.mechanism == "alibi_b1_perm2":
            if T > self.max_len:
                raise ValueError(f"the permuted bias is undefined beyond length {self.max_len}")
            biases = [alibi_bias(T, self.slopes), permuted_bias(T, self.slopes, self.perm)]
        elif self.mechanism in HYBRID_BIAS_BLOCK:
            biases = [None] * len(self.blocks)
            biases[HYBRID_BIAS_BLOCK[self.mechanism]] = alibi_bias(T, self.slopes)
        else:
            biases = [None] * len(self.blocks)
        return rope, biases


def count_params(model):
    return sum(p.numel() for p in model.parameters())
