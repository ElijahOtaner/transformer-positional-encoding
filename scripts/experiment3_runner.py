"""Run Experiment 3 (docs/preregistration-v3.md): arm B1+P2 (`alibi_b1_perm2`), seeds 300-307, up to 3 at a time.

    python3 -m scripts.experiment3_runner OUT_ROOT [--parallel 3] [--device cuda]

Same command per run as Experiment 2 (src.train, --ckpt_every 250 --resume), so the recipe is v2's.
Safe to re-run after a disconnect: finished runs are skipped, unfinished runs resume from state.pt.
No early stop: all 8 runs are run whatever their result.
"""
import argparse
import subprocess
from pathlib import Path

from scripts.experiment2_runner import SEEDS, command, escaped, finished, run_dir

ARM = "alibi_b1_perm2"


def batches(root, parallel):
    todo = [s for s in SEEDS if not finished(root, ARM, s)]
    return [todo[i:i + parallel] for i in range(0, len(todo), parallel)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out_root")
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    Path(a.out_root).mkdir(parents=True, exist_ok=True)
    for seeds in batches(a.out_root, a.parallel):
        print(f"starting {ARM} seeds {seeds}", flush=True)
        procs = []
        for s in seeds:
            log = open(run_dir(a.out_root, ARM, s).with_suffix(".out"), "a")
            procs.append(subprocess.Popen(command(a.out_root, ARM, s, a.device), stdout=log, stderr=subprocess.STDOUT))
        codes = [p.wait() for p in procs]
        for s, c in zip(seeds, codes):
            esc = escaped(run_dir(a.out_root, ARM, s) / "log.csv") if c == 0 else "crashed"
            print(f"  {ARM} seed {s}: exit {c}, escape step {esc}", flush=True)
        if any(codes):
            print("A run exited with an error. Fix it, then re-run this command (it resumes).", flush=True)
            return
    print("ALL v3 RUNS FINISHED", flush=True)


if __name__ == "__main__":
    main()
