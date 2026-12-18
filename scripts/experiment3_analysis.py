"""v3 analysis (docs/preregistration-v3.md sections 4-6). Read-only on the run folders.

    python3 -m scripts.experiment3_analysis V3_ROOT V2_ROOT [--out results/exploratory/v3_analysis]

V3_ROOT holds alibi_b1_perm2_seedS/; V2_ROOT holds the v2 alibi_seedS/ (B12) and alibi_b1_seedS/ (B1) folders.
"""
import argparse
import csv
import json
from pathlib import Path

from scipy.stats import fisher_exact

from scripts.experiment2_analysis import rmst, V, S_MAX
from scripts.experiment2_runner import SEEDS, escaped, run_dir
from scripts.experiment3_runner import ARM

ARMS = {"B12": "alibi", "B1": "alibi_b1", "B1+P2": ARM}


def fisher(a, b, n=8):
    return fisher_exact([[a, n - a], [b, n - b]], alternative="two-sided")[1]


def verdict(e12, ep2, n=8):
    """Preregistered reading of B1+P2's escape count against B12."""
    if ep2 >= 5:
        return "SUFFICIENT: a same-size bias without recency in block 2 is enough (optimization aid)"
    if ep2 <= 2 and fisher(e12, ep2, n) < 0.05:
        return "STRUCTURE NEEDED: the scrambled bias does not do what ALiBi's block-2 bias does"
    return "INCONCLUSIVE"


def load_run(d):
    rows = list(csv.DictReader(open(d / "log.csv")))
    fin = json.loads((d / "final.json").read_text())
    res = (d / "resumes.txt").read_text().splitlines() if (d / "resumes.txt").exists() else []
    return dict(rows=rows, final=fin, resumes=res, esc=escaped(d / "log.csv"))


def load(v3_root, v2_root):
    runs = {}
    for lab, mech in ARMS.items():
        root = v3_root if mech == ARM else v2_root
        for s in SEEDS:
            runs[lab, s] = load_run(run_dir(root, mech, s))
    return runs


def report(runs):
    L = ["== Run checks (B1+P2) =="]
    for s in SEEDS:
        r = runs["B1+P2", s]
        f, flags = r["final"], []
        if int(r["rows"][-1]["step"]) != S_MAX or f.get("steps") != S_MAX:
            flags.append(f"LAST STEP {r['rows'][-1]['step']}")
        if r["resumes"]:
            flags.append(f"resumes: {'; '.join(r['resumes'])}")
        if f.get("device") != "cuda":
            flags.append(f"device {f.get('device')}")
        chk = [x["data_checksum"] for x in r["rows"]] == [x["data_checksum"] for x in runs["B12", s]["rows"]]
        flags.append("data = B12" if chk else "DATA CHECKSUM DIFFERS FROM B12")
        L.append(f"{s}  gpu={f.get('gpu')}  rows={len(r['rows'])}  {' | '.join(flags)}")

    L.append("\n== Escape step per seed ==")
    L.append("seed     " + "  ".join(f"{a:>7s}" for a in ARMS))
    for s in SEEDS:
        L.append(f"{s}      " + "  ".join(f"{str(runs[a, s]['esc'] or '-'):>7s}" for a in ARMS))
    c = {a: sum(runs[a, s]["esc"] is not None for s in SEEDS) for a in ARMS}
    L.append("count    " + "  ".join(f"{c[a]:>5d}/8" for a in ARMS))
    for a in ARMS:
        L.append(f"RMST to 30k {a:6s}: {rmst([runs[a, s]['esc'] for s in SEEDS]):8.0f} steps")

    L.append(f"\nPRIMARY: B12 {c['B12']}/8 vs B1+P2 {c['B1+P2']}/8, Fisher two-sided p = {fisher(c['B12'], c['B1+P2']):.4f}")
    L.append(f"-> {verdict(c['B12'], c['B1+P2'])}")
    L.append(f"(descriptive) B1+P2 vs B1: {c['B1+P2']}/8 vs {c['B1']}/8, p = {fisher(c['B1+P2'], c['B1']):.4f}")

    L.append("\n== Final failure rule, B1+P2 (1,000 test examples, test seed 20,000) ==")
    L.append(" ".join(f"{s}:{'P' if runs['B1+P2', s]['final']['passed_failure_rule'] else 'F'}"
                      f"{runs['B1+P2', s]['final']['min_short_A']:.2f}" for s in SEEDS))
    L.append("max V(s) over training: " + " ".join(f"{max(V(x) for x in runs['B1+P2', s]['rows']):.2f}" for s in SEEDS))
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("v3_root")
    ap.add_argument("v2_root")
    ap.add_argument("--out", default="results/exploratory/v3_analysis")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    text = report(load(a.v3_root, a.v2_root))
    (out / "report.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
