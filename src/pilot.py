"""lr pilot: 4 mechanisms x 4 learning rates = 16 short runs, all with the same seed (so the
same data stream), 4,000 steps, curriculum compressed into those steps (ramp over the first
30%). Metric per run: min(A(8), A(16), A(32)) at n = 8, length 256, final checkpoint.
Selection rule (max-min): pick the lr whose worst mechanism has the highest metric.

    python3 -m src.pilot [--steps 4000] [--out-dir results/pilot_lr] [--redo]

Finished runs are skipped on re-run, so an interrupted pilot resumes where it stopped.
"""
import argparse
import json
import time
from pathlib import Path

from src.model import MECHANISMS
from src.train import run, load_cfg

# 1e-4 was added after the first 12 runs, because the winner (3e-4) sat at the edge of the grid.
# It is the last extension: if 1e-4 wins, it is used. Logged as a deviation in 05.
LRS = (1e-4, 3e-4, 1e-3, 3e-3)
PILOT_SEED = 100          # never used by the main runs (0, 1, 2)


def run_dir(root, mech, lr):
    return Path(root) / f"{mech}_lr{lr:g}"


def pick_lr(table):
    """table: {lr: {mechanism: metric}}. Returns (winner or None on a tie, worst_by_lr, tied_lrs)."""
    worst = {lr: min(v.values()) for lr, v in table.items()}
    best = max(worst.values())
    tied = [lr for lr, w in worst.items() if w == best]
    return (tied[0] if len(tied) == 1 else None), worst, tied


def run_one(root, mech, lr, steps, redo):
    out = run_dir(root, mech, lr)
    if (out / "final.json").exists() and not redo:
        print(f"skip  {out.name} (already finished)", flush=True)
        return
    print(f"\n=== {mech}  lr={lr:g}  seed={PILOT_SEED}  steps={steps} ===", flush=True)
    cfg = load_cfg(["--mechanism", mech, "--seed", str(PILOT_SEED), "--steps", str(steps),
                    "--lr", str(lr), "--out", str(out)])
    t0 = time.perf_counter()
    try:
        run(cfg)
    except FloatingPointError as e:
        # a diverged run is the worst possible outcome for that cell, and the rule must see it
        print(f"DIVERGED: {e}", flush=True)
        out.mkdir(parents=True, exist_ok=True)
        (out / "final.json").write_text(json.dumps(
            {"mechanism": mech, "seed": PILOT_SEED, "steps": steps, "lr": lr,
             "diverged": True, "min_short_A": 0.0}, indent=2))
    print(f"finished in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


def summarize(root):
    table = {lr: {} for lr in LRS}
    for lr in LRS:
        for mech in MECHANISMS:
            f = run_dir(root, mech, lr) / "final.json"
            if not f.exists():
                raise FileNotFoundError(f"missing result: {f}")
            table[lr][mech] = json.loads(f.read_text())["min_short_A"]
    winner, worst, tied = pick_lr(table)

    print("\nmin(A8, A16, A32) at n=8, final checkpoint:")
    print(f"{'':10}" + "".join(f"lr={lr:<10g}" for lr in LRS))
    for mech in MECHANISMS:
        print(f"{mech:10}" + "".join(f"{table[lr][mech]:<13.3f}" for lr in LRS))
    print(f"{'WORST':10}" + "".join(f"{worst[lr]:<13.3f}" for lr in LRS))
    if winner is None:
        print(f"\nTIE between lr = {tied}. The rule does not break ties; decide before the freeze and log it.")
    else:
        print(f"\nmax-min winner: lr = {winner:g}")
    summary = {"table": {f"{lr:g}": v for lr, v in table.items()},
               "worst": {f"{lr:g}": w for lr, w in worst.items()},
               "winner": winner, "tied": tied}
    (Path(root) / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--out-dir", default="results/pilot_lr")
    p.add_argument("--redo", action="store_true", help="rerun cells that already finished")
    a = p.parse_args(argv)
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    for lr in LRS:
        for mech in MECHANISMS:
            run_one(a.out_dir, mech, lr, a.steps, a.redo)
    return summarize(a.out_dir)


if __name__ == "__main__":
    main()