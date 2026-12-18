"""Exploratory: accuracy of a finished run, split by the number of pairs n.

    python3 -m scripts.acc_by_n results/exploratory/rope_fixed32_seed200 [--N 1000]

Loads <run_dir>/config.json and <run_dir>/final.pt, then measures A(d) at length T for
n in {2, 4, 8, 16, 32} and d in {8, 16, 32}, on the fixed test seed. It trains nothing and
writes nothing; it only prints a table. Use it to see whether a low accuracy at n = 8 comes
from crowding (accuracy falls as n grows) or from the circuit itself (low at every n).
"""
import argparse
import json
from pathlib import Path

import torch

from src.eval import accuracy_at, TEST_SEED
from src.model import TinyLM
from src.train import pick_device

NS = (2, 4, 8, 16, 32)
DS = (8, 16, 32)


def acc_by_n(run_dir, N=1000, device="auto", ns=NS, ds=DS):
    """Return {(n, d): accuracy} for a finished run."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    dev = pick_device(device)
    model = TinyLM(cfg["mechanism"])
    model.load_state_dict(torch.load(run_dir / "final.pt", map_location="cpu"))
    model.to(dev)
    return {(n, d): accuracy_at(model, d, n, cfg["T"], N, TEST_SEED, dev) for n in ns for d in ds}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("--N", type=int, default=1000)
    p.add_argument("--device", default="auto")
    a = p.parse_args(argv)
    table = acc_by_n(a.run_dir, a.N, a.device)
    print(f"{a.run_dir}  (N={a.N} per cell, test seed)")
    print(f"{'n':<6}" + "".join(f"A({d})".ljust(9) for d in DS))
    for n in NS:
        print(f"{n:<6}" + "".join(f"{table[(n, d)]:.3f}".ljust(9) for d in DS))


if __name__ == "__main__":
    main()
