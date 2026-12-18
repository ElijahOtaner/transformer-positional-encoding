"""v2 analysis (prereg-v2 sections 4 and 6). Read-only on the run folders.

    python3 -m scripts.experiment2_analysis RUNS_ROOT [--out results/exploratory/v2_analysis]

RUNS_ROOT holds ARM_seedS/ folders with log.csv and final.json. Tag series (D3-D5) are read from
ARM_seedS/tag_series.txt, the output of `python3 -m scripts.tag_probe RUN --series`, when present.
"""
import argparse
import csv
import json
from pathlib import Path

from scipy.stats import fisher_exact

from scripts.experiment2_runner import ARMS, SEEDS, FAIL_D, escaped, run_dir

S_MAX = 30_000
LABEL = {"alibi": "B12", "alibi_b1": "B1", "nope": "N", "alibi_b2": "B2"}


# ---------- primary test ----------
def primary_test(e12, e1, n=8):
    """Two-sided Fisher exact test, B12 vs B1, and the preregistered verdict."""
    _, p = fisher_exact([[e12, n - e12], [e1, n - e1]], alternative="two-sided")
    if e1 >= 4:
        verdict = "refuted"
    elif p < 0.05 and e12 > e1:
        verdict = "supported"
    else:
        verdict = "inconclusive"
    return p, verdict


# ---------- survival ----------
def kaplan_meier(times):
    """times: escape steps, None = censored at S_MAX. Returns [(step, S(step))], S = P(not yet escaped)."""
    events = sorted(t for t in times if t is not None)
    at_risk, s, curve = len(times), 1.0, [(0, 1.0)]
    for t in sorted(set(events)):
        k = events.count(t)
        s *= 1 - k / at_risk
        at_risk -= k
        curve.append((t, s))
    return curve


def rmst(times, tau=S_MAX):
    """Restricted mean time to escape up to tau: the area under the Kaplan-Meier curve."""
    curve, area = kaplan_meier(times), 0.0
    for (t0, s0), (t1, _) in zip(curve, curve[1:] + [(tau, None)]):
        area += s0 * (min(t1, tau) - t0)
    return area


# ---------- tag (D3-D5) ----------
def read_tag_series(path):
    """{step: block1 accuracy} from tag_probe --series output."""
    out = {}
    for line in Path(path).read_text().splitlines()[1:]:
        parts = line.split()
        if len(parts) == 3:
            out[int(parts[0])] = float(parts[2])
    return out


def tag_rebuild_step(tau, s_esc, thr=0.80):
    """First checkpoint at or after the argmin of tau over checkpoints <= s_esc with tau >= thr (None if none)."""
    before = [s for s in sorted(tau) if s <= s_esc]
    if not before:
        return None
    s_min = min(before, key=lambda s: tau[s])
    return next((s for s in sorted(tau) if s >= s_min and tau[s] >= thr), None)


# ---------- loading and checks ----------
def load(root):
    runs = {}
    for arm in ARMS:
        for seed in SEEDS:
            d = run_dir(root, arm, seed)
            rows = list(csv.DictReader(open(d / "log.csv")))
            fin = json.loads((d / "final.json").read_text())
            res = (d / "resumes.txt").read_text().splitlines() if (d / "resumes.txt").exists() else []
            tag = read_tag_series(d / "tag_series.txt") if (d / "tag_series.txt").exists() else None
            runs[arm, seed] = dict(rows=rows, final=fin, resumes=res, tag=tag, esc=escaped(d / "log.csv"))
    return runs


def checksum_mismatches(runs):
    """(seed, step) where the arms' data checksums differ: the shared-data-stream guarantee is broken there."""
    bad = []
    for seed in SEEDS:
        cols = [[r["data_checksum"] for r in runs[arm, seed]["rows"]] for arm in ARMS]
        for i, vals in enumerate(zip(*cols)):
            if len(set(vals)) > 1:
                bad.append((seed, int(runs[ARMS[0], seed]["rows"][i]["step"])))
        if len({len(c) for c in cols}) > 1:
            bad.append((seed, "row count differs"))
    return bad


def V(row):
    return min(float(row[k]) for k in FAIL_D)


# ---------- report ----------
def report(runs):
    L = []
    L.append("== Run checks ==")
    for (arm, seed), r in runs.items():
        f = r["final"]
        last = int(r["rows"][-1]["step"])
        flags = []
        if last != S_MAX or f.get("steps") != S_MAX:
            flags.append(f"LAST STEP {last}")
        if r["resumes"]:
            flags.append(f"resumes: {'; '.join(r['resumes'])}")
        if f.get("device") != "cuda":
            flags.append(f"device {f.get('device')}")
        L.append(f"{LABEL[arm]:4s} {seed}  gpu={f.get('gpu')}  rows={len(r['rows'])}  {' | '.join(flags)}")
    bad = checksum_mismatches(runs)
    L.append(f"data checksum mismatches across arms: {len(bad)} {bad[:5]}")
    gpus = {r["final"].get("gpu") for r in runs.values()}
    L.append(f"GPU models: {sorted(map(str, gpus))}")

    L.append("\n== Escape (primary outcome) ==")
    L.append("seed   " + "  ".join(f"{LABEL[a]:>7s}" for a in ARMS))
    for seed in SEEDS:
        L.append(f"{seed}   " + "  ".join(f"{str(runs[a, seed]['esc'] or '-'):>7s}" for a in ARMS))
    counts = {a: sum(runs[a, s]["esc"] is not None for s in SEEDS) for a in ARMS}
    L.append("count  " + "  ".join(f"{counts[a]:>5d}/8" for a in ARMS))
    for a in ARMS:
        L.append(f"RMST to 30k {LABEL[a]:4s}: {rmst([runs[a, s]['esc'] for s in SEEDS]):8.0f} steps")

    p, verdict = primary_test(counts["alibi"], counts["alibi_b1"])
    L.append(f"\nH-v2: B12 {counts['alibi']}/8 vs B1 {counts['alibi_b1']}/8, Fisher two-sided p = {p:.4f} -> {verdict.upper()}")
    L.append(f"D1 (B2 <= 1/8): {counts['alibi_b2']}/8 -> {'holds' if counts['alibi_b2'] <= 1 else 'FAILS'}")
    L.append(f"D2 (N  <= 1/8): {counts['nope']}/8 -> {'holds' if counts['nope'] <= 1 else 'FAILS'}")

    L.append("\n== Final failure rule (1,000 test examples, test seed 20,000) ==")
    for a in ARMS:
        cells = []
        for s in SEEDS:
            f = runs[a, s]["final"]
            cells.append(f"{s}:{'P' if f['passed_failure_rule'] else 'F'}{f['min_short_A']:.2f}")
        L.append(f"{LABEL[a]:4s} " + " ".join(cells))
    L.append("max V(s) over training (validation): ")
    for a in ARMS:
        L.append(f"{LABEL[a]:4s} " + " ".join(f"{max(V(r) for r in runs[a, s]['rows']):.2f}" for s in SEEDS))

    tagged = [k for k, r in runs.items() if r["tag"]]
    L.append(f"\n== Tag probe (D3-D5): series available for {len(tagged)}/32 runs ==")
    if tagged:
        esc_runs = [k for k in tagged if runs[k]["esc"] is not None]
        d3, d4 = [], []
        for k in esc_runs:
            tau, s_esc = runs[k]["tag"], runs[k]["esc"]
            fin = tau[max(tau)]
            s_tag = tag_rebuild_step(tau, s_esc)
            lead = None if s_tag is None else s_esc - s_tag
            d3.append(fin >= 0.80)
            d4.append(lead is not None and abs(lead) <= 1000)
            L.append(f"{LABEL[k[0]]:4s} {k[1]}  s_esc={s_esc}  final tau={fin:.3f}  s_tag={s_tag}  lead s_esc-s_tag={lead}")
        if esc_runs:
            L.append(f"D3 (every escaper final tau >= 0.80): {sum(d3)}/{len(d3)} -> {'holds' if all(d3) else 'FAILS'}")
            L.append(f"D4 (majority |lead| <= 1000): {sum(d4)}/{len(d4)} -> {'holds' if sum(d4) > len(d4) / 2 else 'FAILS'}")
        L.append("D5 (B1: checkpoints with tau >= 0.6, escape status):")
        for s in SEEDS:
            r = runs["alibi_b1", s]
            if r["tag"]:
                L.append(f"  B1 {s}: {sum(v >= 0.6 for v in r['tag'].values())}/{len(r['tag'])} checkpoints, escaped={r['esc'] is not None}")
    return "\n".join(L)


def plots(runs, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"alibi": "#1f77b4", "alibi_b1": "#ff7f0e", "nope": "#7f7f7f", "alibi_b2": "#2ca02c"}
    fig, ax = plt.subplots(figsize=(6, 4))
    for a in ARMS:
        c = kaplan_meier([runs[a, s]["esc"] for s in SEEDS])
        xs, ys = [p[0] for p in c] + [S_MAX], [p[1] for p in c] + [c[-1][1]]
        ax.step(xs, ys, where="post", label=LABEL[a], color=colors[a])
    ax.set(xlabel="training step", ylabel="fraction not yet escaped", title="Kaplan-Meier escape curves (8 seeds/arm)", ylim=(-0.03, 1.03))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "km_escape.png", dpi=150)

    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True, sharey=True)
    for ax, s in zip(axes.flat, SEEDS):
        for a in ARMS:
            rows = runs[a, s]["rows"]
            ax.plot([int(r["step"]) for r in rows], [V(r) for r in rows], color=colors[a], label=LABEL[a], lw=1)
            if runs[a, s]["esc"]:
                ax.axvline(runs[a, s]["esc"], color=colors[a], ls=":", lw=0.8)
        ax.axhline(0.9, color="k", lw=0.5)
        ax.set_title(f"seed {s}")
    axes[0, 0].legend(fontsize=7)
    fig.supxlabel("step")
    fig.supylabel("V(s) = min A(8,16,32), validation")
    fig.tight_layout()
    fig.savefig(out / "val_curves_by_seed.png", dpi=150)

    if any(r["tag"] for r in runs.values()):
        fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True, sharey=True)
        for ax, s in zip(axes.flat, SEEDS):
            for a in ARMS:
                t = runs[a, s]["tag"]
                if t:
                    ks = sorted(t)
                    ax.plot(ks, [t[k] for k in ks], color=colors[a], label=LABEL[a], lw=1)
                if runs[a, s]["esc"]:
                    ax.axvline(runs[a, s]["esc"], color=colors[a], ls=":", lw=0.8)
            ax.set_title(f"seed {s}")
        axes[0, 0].legend(fontsize=7)
        fig.supxlabel("step")
        fig.supylabel("tag probe accuracy (block-1 output)")
        fig.tight_layout()
        fig.savefig(out / "tag_curves_by_seed.png", dpi=150)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="results/exploratory/v2_analysis")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = load(a.root)
    text = report(runs)
    (out / "report.txt").write_text(text + "\n")
    print(text)
    plots(runs, out)


if __name__ == "__main__":
    main()
