"""EXPLORATORY, not preregistered under v2. Does block 2 USE the block-1 tag? (tag-subspace swap patching)

    python3 -m scripts.tag_ablation RUN_DIR [RUN_DIR ...] [--out FILE]

For each sequence (n = 8, d = 32, T = 256), take the target pair (k, v) at (p, p+1) and one other pair
(k2, v2) at (q, q+1) with v2 != v. Build a copy of the input with the keys k and k2 swapped. At the two
VALUE positions p+1 and q+1, replace the component of the block-1 output that lies in a rank-r subspace
by that component from the swapped copy, then run block 2 as usual.

    tag subspace    : top-r directions of the tag probe's read-out (probe refit here, same recipe as
                      scripts/tag_probe.py, which is not changed)
    random subspace : r random orthonormal directions (control), averaged over several draws

If block 2 finds the target by reading the tag, patching the tag subspace makes the model answer v2
("swap rate" up, accuracy on v down). Patching a random subspace of the same rank should not.
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.tag_probe import _load, _probe_set, _features, value_examples, PROBE_TRAIN_SEED, block1_features
from src.data import sample_batch, N_KEY
from src.eval import cell_seed

ABLATION_SEED = 60_000            # differs from every training, validation, test and probe seed
RANKS = (4, 8, 16, 32)
N_RANDOM = 10


# ---------- the tag subspace ----------
def fit_probe(X, y, n_classes=N_KEY, steps=300, lr=0.05, wd=1e-4):
    """Same recipe as tag_probe.probe_accuracy, but returns the fitted (W, b, mu, sd)."""
    mu, sd = X.mean(0), X.std(0).clamp_min(1e-6)
    Xs = (X - mu) / sd
    W = torch.zeros(X.shape[1], n_classes, requires_grad=True)
    b = torch.zeros(n_classes, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(Xs @ W + b, y).backward()
        opt.step()
    return W.detach(), b.detach(), mu, sd


def tag_basis(W, sd):
    """Orthonormal basis (D, D) of the probe's read-out directions in raw residual space, ordered by
    singular value. Logit c = sum_i h_i W_ic / sd_i + const, so class c reads direction W[:, c] / sd.
    Columns are centered across classes because softmax ignores a shared shift."""
    U = W / sd[:, None]
    U = U - U.mean(1, keepdim=True)
    Q, _, _ = torch.linalg.svd(U, full_matrices=True)
    return Q


def random_basis(D, r, g):
    Q, _ = torch.linalg.qr(torch.randn(D, r, generator=g))
    return Q


def projector(Q, r):
    Qr = Q[:, :r]
    return Qr @ Qr.T


# ---------- the swap ----------
def other_pairs(x, p, y, g):
    """For each row, the key position q of one other pair (random) whose value differs from y.
    Returns q (B,) with -1 where no such pair exists."""
    B, T = x.shape
    q = torch.full((B,), -1, dtype=torch.long)
    for i in range(B):
        cand = [j for j in range(T - 2) if x[i, j] < N_KEY and j != p[i] and x[i, j + 1] != y[i]]
        if cand:
            q[i] = cand[torch.randint(len(cand), (1,), generator=g).item()]
    return q


def swap_keys(x, p, q):
    xs = x.clone()
    rows = torch.arange(len(x))
    xs[rows, p], xs[rows, q] = x[rows, q], x[rows, p]
    return xs


@torch.no_grad()
def patched_logits(model, x, xs, p, q, P):
    """Last-position logits after replacing, at positions p+1 and q+1, the P-component of the block-1
    output of x by the P-component of the block-1 output of xs. P = 0 gives the unpatched model."""
    model.eval()
    _, h1 = block1_features(model, x)
    _, h1s = block1_features(model, xs)
    rows = torch.arange(len(x))
    h = h1.clone()
    for pos in (p + 1, q + 1):
        delta = h1s[rows, pos] - h1[rows, pos]
        h[rows, pos] = h1[rows, pos] + delta @ P
    rope, biases = model.position_terms(x.shape[1], x.device)
    for blk, bias in zip(model.blocks[1:], biases[1:]):
        h = blk(h, rope, bias)
    return model.head(model.ln_f(h))[:, -1]


def rates(logits, y, y2):
    pred = logits.argmax(-1)
    return (pred == y).float().mean().item(), (pred == y2).float().mean().item()


# ---------- one run ----------
def ablation_data(N=1000, n=8, d=32, T=256):
    g = torch.Generator().manual_seed(cell_seed(ABLATION_SEED, T, d, n))
    x, y, p = sample_batch(torch.full((N,), n), torch.full((N,), d), T, g)
    q = other_pairs(x, p, y, g)
    keep = q >= 0
    x, y, p, q = x[keep], y[keep], p[keep], q[keep]
    return x, y, p, q, x[torch.arange(len(x)), q + 1]


def run(model, T=256, ranks=RANKS, n_random=N_RANDOM, batch=250):
    xtr = _probe_set(PROBE_TRAIN_SEED, 1000, 8, 32, T)
    _, f1 = _features(model, xtr)
    X, ylab = value_examples(xtr, f1)
    W, b, mu, sd = fit_probe(X, ylab)
    Qtag = tag_basis(W, sd)
    D = Qtag.shape[0]
    x, y, p, q, y2 = ablation_data(T=T)
    xs = swap_keys(x, p, q)
    g = torch.Generator().manual_seed(ABLATION_SEED + 1)
    rand_Q = [random_basis(D, max(ranks), g) for _ in range(n_random)]

    def evaluate(P):
        out = [patched_logits(model, x[i:i + batch], xs[i:i + batch], p[i:i + batch], q[i:i + batch], P)
               for i in range(0, len(x), batch)]
        return rates(torch.cat(out), y, y2)

    res = {"n_examples": len(x), "clean": evaluate(torch.zeros(D, D)), "full": evaluate(torch.eye(D))}
    for r in ranks:
        res[f"tag_r{r}"] = evaluate(projector(Qtag, r))
        rr = [evaluate(projector(Q, r)) for Q in rand_Q]
        res[f"rand_r{r}"] = tuple(sum(v[k] for v in rr) / len(rr) for k in (0, 1))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    lines = ["EXPLORATORY tag-subspace swap patching. Each cell: accuracy on v / swap rate (answers v2)."]
    for rd in a.runs:
        model, cfg = _load(rd, Path(rd) / "final.pt")
        res = run(model, T=cfg["T"])
        cells = "  ".join(f"{k} {v[0]:.3f}/{v[1]:.3f}" for k, v in res.items() if k != "n_examples")
        lines.append(f"{Path(rd).name}  n={res['n_examples']}  {cells}")
        print(lines[-1], flush=True)
    if a.out:
        Path(a.out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
