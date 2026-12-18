"""Exploratory: is each value tagged with its key after block 1? (linear probe, read-only)

    python3 -m scripts.tag_probe results/runs/alibi_seed0            # final checkpoint
    python3 -m scripts.tag_probe results/exploratory/pilot/RUN --series   # every checkpoint in RUN/ckpt

At every VALUE position q (n = 8 pairs per sequence, target distance d = 32, length 256), take the
residual stream after block 1 and fit a linear softmax classifier that predicts the key at q - 1
(64 classes). Baseline: the same probe on the block-1 INPUT (token embedding, plus the position
embedding for learned absolute), which cannot know the key because values are drawn independently
of keys, so it should sit at chance (1/64).

The probe is trained on sequences from PROBE_TRAIN_SEED and scored on sequences from
PROBE_TEST_SEED; both differ from every training, validation and test seed. Decodable is not the
same as used: a high score says the tag is linearly present, not that block 2 reads it.
"""
import argparse
import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F

from src.data import sample_batch, VAL0, N_VAL, N_KEY
from src.eval import cell_seed
from src.model import TinyLM

PROBE_TRAIN_SEED, PROBE_TEST_SEED = 40_000, 50_000


@torch.no_grad()
def block1_features(model, x):
    """(h0, h1): residual stream before and after block 1, each (B, T, D)."""
    model.eval()
    B, T = x.shape
    h0 = model.tok(x)
    if model.mechanism == "learned":
        h0 = h0 + model.pos(torch.arange(T, device=x.device))
    rope, biases = model.position_terms(T, x.device)
    h1 = model.blocks[0](h0, rope, biases[0])
    return h0, h1


def value_examples(x, feats):
    """Rows of feats at value positions q >= 1, and the token at q - 1 (the key) as the label."""
    is_val = (x >= VAL0) & (x < VAL0 + N_VAL)
    is_val[:, 0] = False
    b, q = is_val.nonzero(as_tuple=True)
    return feats[b, q], x[b, q - 1]


def probe_accuracy(Xtr, ytr, Xte, yte, n_classes=N_KEY, steps=300, lr=0.05, wd=1e-4):
    """Full-batch multinomial logistic regression on standardized features. Returns test accuracy."""
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    W = torch.zeros(Xtr.shape[1], n_classes, requires_grad=True)
    b = torch.zeros(n_classes, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=lr, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(Xtr @ W + b, ytr).backward()
        opt.step()
    with torch.no_grad():
        return ((Xte @ W + b).argmax(-1) == yte).float().mean().item()


def _probe_set(base_seed, N, n, d, T):
    g = torch.Generator().manual_seed(cell_seed(base_seed, T, d, n))
    x, _, _ = sample_batch(torch.full((N,), n), torch.full((N,), d), T, g)
    return x


@torch.no_grad()
def _features(model, x, batch=200):
    out0, out1 = [], []
    for i in range(0, len(x), batch):
        h0, h1 = block1_features(model, x[i:i + batch])
        out0.append(h0)
        out1.append(h1)
    return torch.cat(out0), torch.cat(out1)


def tag_probe(model, n=8, d=32, T=256, n_train=1000, n_test=500):
    """{'input': accuracy on block-1 input, 'block1': accuracy on block-1 output}."""
    xtr, xte = _probe_set(PROBE_TRAIN_SEED, n_train, n, d, T), _probe_set(PROBE_TEST_SEED, n_test, n, d, T)
    f0tr, f1tr = _features(model, xtr)
    f0te, f1te = _features(model, xte)
    res = {}
    for name, ftr, fte in (("input", f0tr, f0te), ("block1", f1tr, f1te)):
        Xtr, ytr = value_examples(xtr, ftr)
        Xte, yte = value_examples(xte, fte)
        res[name] = probe_accuracy(Xtr, ytr, Xte, yte)
    return res


def _load(run_dir, weights):
    cfg = json.loads((Path(run_dir) / "config.json").read_text())
    model = TinyLM(cfg["mechanism"], n_layers=cfg.get("n_layers") or 2)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    return model, cfg


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--series", action="store_true", help="probe every checkpoint in RUN/ckpt")
    a = ap.parse_args(argv)
    run = Path(a.run_dir)
    if a.series:
        ckpts = sorted((run / "ckpt").glob("step*.pt"), key=lambda p: int(re.findall(r"\d+", p.stem)[0]))
        print("step    input   block1")
        for c in ckpts:
            model, cfg = _load(run, c)
            r = tag_probe(model, T=cfg["T"])
            print(f"{int(re.findall(r'[0-9]+', c.stem)[0]):<7} {r['input']:.3f}   {r['block1']:.3f}", flush=True)
    else:
        model, cfg = _load(run, run / "final.pt")
        r = tag_probe(model, T=cfg["T"])
        print(f"{run}  mechanism={cfg['mechanism']}  probe input {r['input']:.3f}  block1 {r['block1']:.3f}  (chance {1 / N_KEY:.3f})")


if __name__ == "__main__":
    main()
