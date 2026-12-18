"""Run the 12 main runs: 4 mechanisms x seeds 0, 1, 2.

    caffeinate -i python3 -m src.run_all [--out-dir results/runs] [--redo]

lr and S come only from configs/default.yaml (no command-line overrides), so no run can
accidentally get different settings.

Order: seed 0 for all four mechanisms, then seed 1, then seed 2. If time runs out, you hold
complete seeds across every mechanism instead of every seed of just some mechanisms.

Finished runs (final.json exists) are skipped, so an interrupted script resumes where it
stopped. A run that was interrupted mid-training restarts from step 0.

A run that fails the failure rule (A < 0.90) is a result: it is saved and the script moves on.
A run that diverges (non-finite loss) is recorded as failed with a "diverged" flag, and the
script moves on. Any other error stops the script, so a bug is not hidden.
"""
import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

from src.model import MECHANISMS
from src.train import run, load_cfg

SEEDS = (0, 1, 2)          # the pilot used seed 100, which is never reused here


def run_dir(root, mech, seed):
    return Path(root) / f"{mech}_seed{seed}"


def status_of(result):
    if result.get("diverged"):
        return "DIVERGED"
    return "passed" if result["passed_failure_rule"] else "failed"


def summarize(root, plan):
    """Print and save one row per planned run, whether or not it has finished."""
    rows = []
    for mech, seed in plan:
        f = run_dir(root, mech, seed) / "final.json"
        if not f.exists():
            rows.append(dict(mechanism=mech, seed=seed, status="missing",
                             A8="", A16="", A32="", minutes=""))
            continue
        r = json.loads(f.read_text())
        fa = r.get("final_A") or {}
        rows.append(dict(mechanism=mech, seed=seed, status=status_of(r),
                         A8=fa.get("8", ""), A16=fa.get("16", ""), A32=fa.get("32", ""),
                         minutes=round(r["train_seconds"] / 60, 1) if "train_seconds" in r else ""))

    with open(Path(root) / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def fmt(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)

    print("\nfinal accuracy at n=8, length 256 (the failure rule needs all three >= 0.90):")
    print(f"{'mechanism':<10}{'seed':<6}{'status':<10}{'A(8)':<8}{'A(16)':<8}{'A(32)':<8}{'minutes'}")
    for r in rows:
        print(f"{r['mechanism']:<10}{r['seed']:<6}{r['status']:<10}{fmt(r['A8']):<8}"
              f"{fmt(r['A16']):<8}{fmt(r['A32']):<8}{r['minutes']}")
    counts = Counter(r["status"] for r in rows)
    print("\n" + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    print("Failed and diverged runs are reported, not interpreted.")
    return rows


def main(argv=None, overrides=()):
    """`overrides` is for tests only (tiny runs); the command line cannot change lr or S."""
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results/runs")
    p.add_argument("--redo", action="store_true", help="retrain runs that already finished")
    a = p.parse_args(argv)
    root = Path(a.out_dir)
    root.mkdir(parents=True, exist_ok=True)

    plan = [(mech, seed) for seed in SEEDS for mech in MECHANISMS]

    # print the settings once, so you can check them before hours of training
    first = load_cfg(["--mechanism", plan[0][0], "--seed", str(plan[0][1]), *overrides])
    print(f"{len(plan)} runs | steps={first['steps']} lr={first['lr']} batch={first['batch']} "
          f"warmup={first['warmup']} wd={first['wd']} clip={first['clip']} | "
          f"seeds={list(SEEDS)} | output: {root}", flush=True)

    t_start = time.perf_counter()
    for k, (mech, seed) in enumerate(plan, 1):
        out = run_dir(root, mech, seed)
        if (out / "final.json").exists() and not a.redo:
            print(f"[{k}/{len(plan)}] skip {out.name} (already finished)", flush=True)
            continue
        if a.redo:
            (out / "final.json").unlink(missing_ok=True)

        print(f"\n=== [{k}/{len(plan)}] {mech} seed {seed} ===", flush=True)
        cfg = load_cfg(["--mechanism", mech, "--seed", str(seed), "--out", str(out), *overrides])
        t0 = time.perf_counter()
        try:
            run(cfg)
        except FloatingPointError as e:
            print(f"DIVERGED: {e}", flush=True)
            out.mkdir(parents=True, exist_ok=True)
            (out / "final.json").write_text(json.dumps(
                {"mechanism": mech, "seed": seed, "steps": cfg["steps"], "lr": cfg["lr"],
                 "diverged": True, "passed_failure_rule": False, "final_A": None}, indent=2))
        print(f"finished in {(time.perf_counter() - t0) / 60:.1f} min "
              f"(total so far {(time.perf_counter() - t_start) / 60:.0f} min)", flush=True)

    return summarize(root, plan)


if __name__ == "__main__":
    main()
