"""EXPLORATORY, post hoc (after v2, after the v3 freeze, before the v3 result). Not preregistered. Read-only.

Gradient flow into block 2's attention at initialization, B12 (`alibi`) vs B1+P2 (`alibi_b1_perm2`) vs B1 (`alibi_b1`).

    python3 -m scripts.grad_init [--out results/exploratory/grad_init/output.txt]

At the last row of block 2 (the only row the loss reads), for one head with attention p and value vectors v_j:
    dL/ds_t = p_t * (v_t - vbar) . g,   vbar = sum_j p_j v_j,  g = dL/do
Factor 1 = p_t (attention on the target value position t = key position + 1, distance d - 1 from the end).
Factor 2 = (v_t - vbar) . g = (dL/ds_t) / p_t.
Table 1: bias-only p_t relative to uniform (1/256), averaged over d in [3,16] (curriculum start) and [3,128].
Table 2: real gradients at initialization, seeds 300-307, 512 sequences with d in [3,16], the training n mix, seed 90,000.
"""
import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from src.attention import alibi_slopes
from src.data import sample_batch
from scripts.experiment3_init_check import build, SEEDS

T = 256
ARMS = ("alibi", "alibi_b1_perm2", "alibi_b1")


def bias_only_pt(bias_values, slope, target_dist):
    """p_t from the bias alone: softmax over -slope * bias_values (one value per distance 0..T-1), at target_dist."""
    p = torch.softmax(-slope * bias_values.float(), -1)
    return p[target_dist]


def block2_score_grads(model, x, y):
    """dL/ds and p at block 2's last row: (B, H, T) each, and the loss. s = q.k/sqrt(dh) + bias, loss at the last position."""
    _, biases = model.position_terms(T, x.device)
    h = model.blocks[0](model.tok(x), None, biases[0])
    blk = model.blocks[1]
    a = blk.attn
    z = blk.ln1(h)
    B = z.shape[0]
    q, k, v = (t.view(B, T, a.H, a.dh).transpose(1, 2) for t in a.qkv(z).chunk(3, -1))
    b2 = biases[1]
    if b2 is None:
        b2 = torch.zeros(T, T).masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))[None]
    s = q @ k.transpose(-1, -2) / math.sqrt(a.dh) + b2[None]
    s.retain_grad()
    p = s.softmax(-1)
    h = h + a.out((p @ v).transpose(1, 2).reshape(B, T, -1))
    h = h + blk.ffn(blk.ln2(h))
    loss = F.cross_entropy(model.head(model.ln_f(h))[:, -1], y)
    loss.backward()
    return s.grad[:, :, -1, :], p[:, :, -1, :].detach(), loss.item()


def table1():
    m = alibi_slopes(4)
    L = ["Table 1. Bias-only p_t / (1/256), per head h1..h4 (slopes 1/4, 1/16, 1/64, 1/256)"]
    for lo, hi in ((3, 16), (3, 128)):
        dist = torch.arange(lo, hi + 1) - 1
        al = [bias_only_pt(torch.arange(T), m[h], dist).mean().item() * T for h in range(4)]
        L.append(f"  d in [{lo},{hi}]  ALiBi: " + " ".join(f"{v:5.1f}x" for v in al))
        for s in SEEDS:
            perm = build("alibi_b1_perm2", s).perm
            r = [bias_only_pt(perm[h], m[h], dist).mean().item() * T for h in range(4)]
            L.append(f"  d in [{lo},{hi}]  P2 seed {s}: " + " ".join(f"{v:5.1f}x" for v in r))
    return L


def table2(N=512, seed=90_000):
    g = torch.Generator().manual_seed(seed)
    n = 2 ** torch.randint(1, 6, (N,), generator=g)
    d = torch.randint(3, 17, (N,), generator=g)
    x, y, pos = sample_batch(n, d, T, g)
    idx = (pos + 1)[:, None, None].expand(-1, 4, 1)
    L = ["Table 2. Real gradients at block 2's last row, initialization, mean over seeds 300-307 (h1..h4)"]
    for arm in ARMS:
        rows = []
        for s in SEEDS:
            model = build(arm, s)
            G, P, _ = block2_score_grads(model, x, y)
            sig, pt = -G.gather(2, idx).squeeze(-1), P.gather(2, idx).squeeze(-1)
            mask = torch.ones_like(G, dtype=torch.bool).scatter_(2, idx, False)
            others = G.masked_select(mask).view(N, 4, T - 1).pow(2).mean(-1).sqrt()
            rows.append(torch.stack([sig.mean(0), pt.mean(0), (sig / pt).mean(0), others.mean(0)]))
        r = torch.stack(rows)
        L.append(f"  {arm}")
        for i, name in enumerate(("signal -dL/ds_t", "p_t", "factor 2 = signal/p_t", "rms dL/ds_j, other keys")):
            L.append(f"    {name:26s} " + " ".join(f"{v:+.2e}" for v in r[:, i].mean(0).tolist()))
        L.append(f"    {'seeds with signal > 0':26s} " + " ".join(str(int((r[:, 0, h] > 0).sum())) for h in range(4)))
    return L


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/exploratory/grad_init/output.txt")
    a = ap.parse_args(argv)
    text = "\n".join(table1() + [""] + table2())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
