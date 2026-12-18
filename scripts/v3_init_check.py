"""v3 manipulation check at initialization (no training, read-only). Preregistered in docs/preregistration-v3.md.

    python3 -m scripts.v3_init_check [--out results/exploratory/v3_analysis/init_check.txt]

For each seed 300-307, B12 (`alibi`) and B1+P2 (`alibi_b1_perm2`) are built exactly as train.py builds them:
  1. identical initial weights (else the pairing with v2 is broken);
  2. block-2 attention entropy at the last row (the only row that reaches the loss), per head, mean over
     256 sequences (n = 8, d = 32, length 256, sequence seed 80,000), for both models;
  3. bias only (no content scores): share of softmax(last-row bias) on the 16 most recent keys, and
     sigma^-1(0), the distance that receives bias 0 (ALiBi: distance 0).
"""
import argparse
from pathlib import Path

import torch

from scripts.attention_probe import attention_probs
from src.data import sample_batch
from src.model import TinyLM, PERM_SEED_OFFSET

SEEDS = tuple(range(300, 308))
SEQ_SEED, N_SEQ, T = 80_000, 256, 256
RECENT_K, RECENT_FLAG = 16, 0.25


def build(mech, seed):
    """Same order as train.py: global seed, then the model."""
    torch.manual_seed(seed)
    kw = {"perm_seed": PERM_SEED_OFFSET + seed} if mech == "alibi_b1_perm2" else {}
    return TinyLM(mech, **kw).eval()


def same_init(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return all(torch.equal(sa[k], sb[k]) for k in sa)     # alibi's keys; b also holds `perm`


def last_row_entropy(model, x):
    """(H,) mean entropy (nats) of block-2 attention at the last position."""
    p = attention_probs(model, x)[1][:, :, -1, :]          # (B, H, T)
    return -(p * p.clamp_min(1e-30).log()).sum(-1).mean(0)


def recent_share(bias_last_row, k=RECENT_K):
    """(H,) softmax(bias) mass on the k most recent keys (the last k columns)."""
    return bias_last_row.softmax(-1)[:, -k:].sum(-1)


def zero_bias_distance(perm):
    """(H,) sigma^-1(0): the distance delta with perm[h, delta] = 0."""
    return (perm == 0).float().argmax(-1)


def check(seeds=SEEDS):
    g = torch.Generator().manual_seed(SEQ_SEED)
    x, _, _ = sample_batch(torch.full((N_SEQ,), 8), torch.full((N_SEQ,), 32), T, g)
    rows = []
    for s in seeds:
        b12, p2 = build("alibi", s), build("alibi_b1_perm2", s)
        _, bias12 = b12.position_terms(T, "cpu")
        _, biasp2 = p2.position_terms(T, "cpu")
        with torch.no_grad():
            rows.append(dict(seed=s, same_init=same_init(b12, p2),
                             same_block1=torch.equal(bias12[0], biasp2[0]),
                             same_values=torch.equal(bias12[1][:, -1].sort(-1).values, biasp2[1][:, -1].sort(-1).values),
                             H12=last_row_entropy(b12, x), Hp2=last_row_entropy(p2, x),
                             rec12=recent_share(bias12[1][:, -1]), recp2=recent_share(biasp2[1][:, -1]),
                             zero=zero_bias_distance(p2.perm)))
    return rows


def report(rows):
    f = lambda t: " ".join(f"{v:.3f}" for v in t.tolist())
    L = ["seed  init  blk1  vals | entropy B12 (h1..h4)     | entropy B1+P2           | max|dH| | recent16 B12 h1 | recent16 P2 (h1..h4)    | sigma^-1(0) (h1..h4)"]
    for r in rows:
        dH = (r["H12"] - r["Hp2"]).abs().max().item()
        flag = "  FLAG" if r["recp2"][0] > RECENT_FLAG else ""
        L.append(f"{r['seed']}  {'ok' if r['same_init'] else 'DIFF'}    {'ok' if r['same_block1'] else 'DIFF'}    "
                 f"{'ok' if r['same_values'] else 'DIFF'}   | {f(r['H12'])} | {f(r['Hp2'])} | {dH:.4f}  | "
                 f"{r['rec12'][0]:.3f}           | {f(r['recp2'])} | {r['zero'].long().tolist()}{flag}")
    L.append(f"uniform over 256 keys: entropy {torch.log(torch.tensor(256.)).item():.3f} nats; "
             f"recent16 under a uniform draw ~ {RECENT_K / 256:.3f}; FLAG = steep head (h1) recent16 > {RECENT_FLAG}")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/exploratory/v3_analysis/init_check.txt")
    a = ap.parse_args(argv)
    text = report(check())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
