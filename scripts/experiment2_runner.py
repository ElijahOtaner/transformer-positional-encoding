"""Run the v2 factorial (prereg-v2 + amendment 1): 4 arms x seeds 300-307, up to 3 runs at a time.

    python3 -m scripts.experiment2_runner OUT_ROOT [--parallel 3] [--device cuda]

Safe to re-run after a disconnect: finished runs are skipped, unfinished runs resume from state.pt.
Order (section 5): the ALiBi calibration arm first, then block-1-only, plain NoPE, block-2-only.
Early stop: once 4 ALiBi seeds have finished without escaping, no new run starts.
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

ARMS = ("alibi", "alibi_b1", "nope", "alibi_b2")          # B12 (calibration), B1, N, B2
SEEDS = tuple(range(300, 308))
FAIL_D = ("A8", "A16", "A32")


def escaped(log_path):
    """Escape (prereg-v2 section 3): two consecutive log rows with min(A8, A16, A32) >= 0.90,
    or the final row alone when it is the last one. Returns the escape step, or None (censored)."""
    rows = list(csv.DictReader(open(log_path)))
    v = [min(float(r[k]) for k in FAIL_D) for r in rows]
    for i, x in enumerate(v):
        if x >= 0.90 and (i + 1 == len(v) or v[i + 1] >= 0.90):
            return int(rows[i]["step"])
    return None


def run_dir(root, arm, seed):
    return Path(root) / f"{arm}_seed{seed}"


def finished(root, arm, seed):
    return (run_dir(root, arm, seed) / "final.json").exists()


def calibration_failures(root):
    """Number of finished ALiBi seeds that did not escape."""
    return sum(1 for s in SEEDS if finished(root, "alibi", s)
               and escaped(run_dir(root, "alibi", s) / "log.csv") is None)


def stop_now(root):
    return calibration_failures(root) >= 4


def command(root, arm, seed, device):
    return [sys.executable, "-m", "src.train", "--mechanism", arm, "--seed", str(seed),
            "--ckpt_every", "250", "--resume", "--device", device, "--out", str(run_dir(root, arm, seed))]


def batches(root, parallel):
    """Unfinished (arm, seed) pairs in the preregistered order, grouped so no batch mixes arms."""
    for arm in ARMS:
        todo = [s for s in SEEDS if not finished(root, arm, s)]
        for i in range(0, len(todo), parallel):
            yield arm, todo[i:i + parallel]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out_root")
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    Path(a.out_root).mkdir(parents=True, exist_ok=True)
    for arm, seeds in batches(a.out_root, a.parallel):
        if stop_now(a.out_root):
            print(f"EARLY STOP: {calibration_failures(a.out_root)} ALiBi seeds did not escape. No new runs.", flush=True)
            return
        print(f"starting {arm} seeds {seeds}", flush=True)
        procs = []
        for s in seeds:
            log = open(run_dir(a.out_root, arm, s).with_suffix(".out"), "a")
            procs.append(subprocess.Popen(command(a.out_root, arm, s, a.device), stdout=log, stderr=subprocess.STDOUT))
        codes = [p.wait() for p in procs]
        for s, c in zip(seeds, codes):
            esc = escaped(run_dir(a.out_root, arm, s) / "log.csv") if c == 0 else "crashed"
            print(f"  {arm} seed {s}: exit {c}, escape step {esc}", flush=True)
        if any(codes):
            print("A run exited with an error. Fix it, then re-run this command (it resumes).", flush=True)
            return
    if stop_now(a.out_root):
        print(f"EARLY STOP: {calibration_failures(a.out_root)} ALiBi seeds did not escape.", flush=True)
    else:
        print("ALL v2 RUNS FINISHED", flush=True)


if __name__ == "__main__":
    main()
