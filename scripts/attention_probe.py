"""Exploratory: where do the heads of a finished run look?

    python3 -m scripts.attention_probe results/exploratory/rope_fixed32_seed200 [--n 8] [--d 32] [--N 1000]

Recomputes the attention probabilities of both blocks by hand (checked against the real
forward pass in tests/test_attention_probe.py) on the fixed test cell (n, d), and reports:

  Block 1, at every VALUE position q: how much attention goes to itself (offset 0), the previous
  token = its key (offset 1), offset 2, and everything else. A model that tags each value with its
  key needs some head with a large "prev" mass.

  Block 2, at the LAST position (the query key): how much attention goes to the target value
  (p + 1), the target key (p), the other values, QRY, itself, and everything else. Retrieval needs a
  head with a large "target value" mass.

  Sharpness: normalized entropy of the attention rows (1 = exactly uniform over the allowed keys,
  0 = one-hot) and the mean largest probability. This separates "attends uniformly" from "attends
  sharply to something the table above does not track".

It trains nothing and writes nothing. Attention mass is an observation, not proof of a mechanism.
"""
import argparse
import json
import math
from pathlib import Path

import torch

from src.attention import apply_rope
from src.data import sample_batch, VAL0, N_VAL
from src.eval import cell_seed, TEST_SEED
from src.model import TinyLM
from src.train import pick_device


def block_probs(blk, h, rope, bias):
    """Attention probabilities of one block, recomputed by hand from the block input h.
    Returns (probs (B, H, T, T), attention output (B, T, D))."""
    a = blk.attn
    x = blk.ln1(h)
    B, T, D = x.shape
    q, k, v = a.qkv(x).chunk(3, dim=-1)
    q, k, v = (t.view(B, T, a.H, a.dh).transpose(1, 2) for t in (q, k, v))
    if rope is not None:
        q, k = apply_rope(q, *rope), apply_rope(k, *rope)
    s = q @ k.transpose(-1, -2) / math.sqrt(a.dh)
    if bias is not None:                                   # ALiBi bias already holds the causal -inf
        s = s + bias[None]
    else:
        causal = torch.ones(T, T, dtype=torch.bool, device=s.device).tril()
        s = s.masked_fill(~causal, float("-inf"))
    probs = s.softmax(-1)
    y = (probs @ v).transpose(1, 2).reshape(B, T, D)
    return probs, a.out(y)


@torch.no_grad()
def attention_probs(model, x):
    """List with one (B, H, T, T) probability tensor per block, along the model's real forward pass."""
    model.eval()
    B, T = x.shape
    h = model.tok(x)
    if model.mechanism == "learned":
        h = h + model.pos(torch.arange(T, device=x.device))
    rope, biases = model.position_terms(T, x.device)    # per block: rope_alibi1 has the bias in block 1 only
    out = []
    for blk, bias in zip(model.blocks, biases):
        out.append(block_probs(blk, h, rope, bias)[0])
        h = blk(h, rope, bias)
    return out


def layer_stats(p0, p1, x, p):
    """Batch sums of attention-mass statistics, per head.

    p0, p1 : (B, H, T, T) probabilities of block 1 and block 2.   x : (B, T) tokens.
    p      : (B,) position of the target key (the target value sits at p + 1)."""
    B, H, T, _ = p0.shape
    is_val = (x >= VAL0) & (x < VAL0 + N_VAL)                    # value tokens (keys, filler, QRY are not)
    st = {"n_val": is_val.sum().to(p0.dtype), "B": torch.tensor(float(B), device=p0.device)}
    # block 1, queries at value positions q, mass on position q - offset
    for name, off in (("self", 0), ("prev", 1), ("off2", 2)):
        diag = p0.diagonal(-off, dim1=-2, dim2=-1)               # (B, H, T - off): [..., i] = probs[i + off, i]
        st[name] = (diag * is_val[:, None, off:]).sum((0, 2))
    # block 2, the last position
    row = p1[:, :, T - 1, :]                                     # (B, H, T)
    gather = lambda pos: row.gather(2, pos[:, None, None].expand(B, H, 1)).squeeze(-1)
    st["tgt_val"] = gather(p + 1).sum(0)
    st["tgt_key"] = gather(p).sum(0)
    st["all_val"] = (row * is_val[:, None, :]).sum((0, 2))
    st["qry"] = row[:, :, T - 2].sum(0)
    st["self_last"] = row[:, :, T - 1].sum(0)
    # sharpness: entropy of each attention row divided by the entropy of uniform attention over the keys
    # it is allowed to see (1 = uniform, 0 = one-hot), and the largest probability in the row
    ent = lambda pr: -torch.xlogy(pr, pr).sum(-1)
    n_keys = torch.log(torch.arange(1, T + 1, device=p0.device, dtype=p0.dtype)).clamp_min(1e-12)
    st["ent1"] = ((ent(p0) / n_keys) * is_val[:, None, :]).sum((0, 2))      # queries at value positions
    st["max1"] = (p0.amax(-1) * is_val[:, None, :]).sum((0, 2))
    st["ent2"] = (ent(row) / n_keys[T - 1]).sum(0)                          # last position
    st["max2"] = row.amax(-1).sum(0)
    return st


@torch.no_grad()
def probe(model, d, n, T, N, base_seed, device, batch=100):
    """Accuracy and per-head attention masses on the fixed test cell (n, d)."""
    g = torch.Generator().manual_seed(cell_seed(base_seed, T, d, n))
    x, y, p = sample_batch(torch.full((N,), n), torch.full((N,), d), T, g)
    tot, correct = None, 0
    for i in range(0, N, batch):
        xb = x[i:i + batch].to(device)
        probs = attention_probs(model, xb)
        s = layer_stats(probs[0], probs[1], xb, p[i:i + batch].to(device))
        tot = s if tot is None else {k: tot[k] + s[k] for k in s}
        correct += (model(xb)[:, -1].argmax(-1).cpu() == y[i:i + batch]).sum().item()
    tot = {k: v.cpu() for k, v in tot.items()}
    L1 = {k: tot[k] / tot["n_val"] for k in ("self", "prev", "off2")}
    L1["other"] = 1 - L1["self"] - L1["prev"] - L1["off2"]
    L2 = {k: tot[k] / tot["B"] for k in ("tgt_val", "tgt_key", "qry", "self_last")}
    L2["other_val"] = tot["all_val"] / tot["B"] - L2["tgt_val"]
    L2["other"] = 1 - L2["tgt_val"] - L2["tgt_key"] - L2["other_val"] - L2["qry"] - L2["self_last"]
    sharp = {"ent1": tot["ent1"] / tot["n_val"], "max1": tot["max1"] / tot["n_val"],
             "ent2": tot["ent2"] / tot["B"], "max2": tot["max2"] / tot["B"]}
    return {"acc": correct / N, "layer1": L1, "layer2": L2, "sharp": sharp}


def _table(title, cols, stats):
    print(f"\n{title}")
    print("head  " + "".join(c.ljust(14) for c in cols))
    H = len(next(iter(stats.values())))
    for h in range(H):
        print(f"{h + 1:<6}" + "".join(f"{float(stats[k][h]):.3f}".ljust(14) for k in stats))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--d", type=int, default=32)
    ap.add_argument("--N", type=int, default=1000)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    run_dir = Path(a.run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    dev = pick_device(a.device)
    model = TinyLM(cfg["mechanism"], n_layers=cfg.get("n_layers") or 2)
    model.load_state_dict(torch.load(run_dir / "final.pt", map_location="cpu"))
    model.to(dev)
    r = probe(model, a.d, a.n, cfg["T"], a.N, TEST_SEED, dev)
    print(f"{run_dir}  mechanism={cfg['mechanism']}  n={a.n} d={a.d} N={a.N}  accuracy={r['acc']:.3f}")
    _table("Block 1: attention mass at value positions (rows sum to 1)",
           ["self", "prev (key)", "offset 2", "other"], r["layer1"])
    _table("Block 2: attention mass at the last position (rows sum to 1)",
           ["target value", "target key", "other values", "QRY", "self", "other"],
           {"tgt_val": r["layer2"]["tgt_val"], "tgt_key": r["layer2"]["tgt_key"],
            "other_val": r["layer2"]["other_val"], "qry": r["layer2"]["qry"],
            "self_last": r["layer2"]["self_last"], "other": r["layer2"]["other"]})
    _table("Sharpness: normalized entropy (1 = uniform attention, 0 = one-hot) and mean largest probability",
           ["block 1 entropy", "block 1 max p", "block 2 entropy", "block 2 max p"], r["sharp"])


if __name__ == "__main__":
    main()
