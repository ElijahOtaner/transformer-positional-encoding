"""Swap-patching result figures (redrawn). Read-only on results/. Run from the repo root:
    python3 report/fig_patching.py
Writes report/figs/f14a_patch_bars.png and f14b_patch_rank.png.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import textwrap

SRC = Path("results/exploratory/v2_analysis/tag_ablation.txt")
OUT = Path("report/figs")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def load():
    """{seed: {condition: (accuracy on v, swap rate)}} from the tag_ablation report."""
    pat = {}
    for line in SRC.read_text().splitlines()[1:]:
        parts = line.split()
        d = {}
        for i in range(2, len(parts), 2):
            a, b = parts[i + 1].split("/")
            d[parts[i]] = (float(a), float(b))
        pat[int(parts[0].split("seed")[1])] = d
    return pat


pat = load()
ss = sorted(pat)
x = np.arange(len(ss))

# ---------- (a) means over the 7 escaped seeds at r = 16, range lines = min to max across seeds ----------
def stats(cond, j):
    v = np.array([pat[s][cond][j] for s in ss])
    return v.mean(), v.mean() - v.min(), v.max() - v.mean()

COND = {  # one colour per patch condition, the same in both panels
    "clean": ("No patch (clean)", "#bdbdbd"),
    "tag_r16": ("Swap the probe's top 16 directions (tag patch)", "#08519c"),
    "rand_r16": ("Swap 16 random directions (random patch)", "#9ecae1"),
    "full": ("Swap all 128 directions (full patch)", "#7f2704"),
}
PANELS = [(["clean", "tag_r16", "rand_r16"], 0, "mean fraction answering the original $v$"),
          (["tag_r16", "full"], 1, "mean fraction answering $v_2$")]
fig = plt.figure(figsize=(12, 3.9))
gs = fig.add_gridspec(1, 4, width_ratios=[2.6, 3, 2.8, 2], wspace=0.45)
for col, (conds, j, ylab) in zip((1, 3), PANELS):
    ax = fig.add_subplot(gs[0, col])
    for i, cond in enumerate(conds):
        m, lo, hi = stats(cond, j)
        lab, c = COND[cond]
        ax.bar(i, m, 0.5, color=c, label=lab, yerr=[[lo], [hi]], capsize=5, error_kw=dict(lw=1.1, ecolor="k"))
        ax.text(i, m + hi + 0.02, f"{m:.2f}", va="bottom", ha="center", fontsize=11)
    ax.set_xticks([]); ax.set_xlim(-0.6, len(conds) - 0.4)
    ax.set_ylabel(ylab, fontsize=11); ax.set_ylim(0, 1.12)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    h, l = ax.get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="k", lw=1.1, marker="_", ms=8)); l.append("Range across the 7 seeds")
    lax = fig.add_subplot(gs[0, col - 1]); lax.axis("off")
    lax.legend(h, [textwrap.fill(x, 19) for x in l], loc="center right", fontsize=13.5, frameon=False,
               handlelength=1.4, labelspacing=0.9)
fig.savefig(OUT / "f14a_patch_bars.png", dpi=220, bbox_inches="tight")
plt.close(fig)

# ---------- (b) swap rate vs number of directions swapped ----------
R = [4, 8, 16, 32]
fig, ax = plt.subplots(figsize=(7, 4.2))
cols = plt.cm.tab10(np.arange(len(ss)))
for c, s in zip(cols, ss):
    y = [pat[s][f"tag_r{r}"][1] for r in R] + [pat[s]["full"][1]]
    ax.plot(R + [128], y, "o-", ms=4, color=c, label=f"seed {s}")   # nothing between 32 and 128 was measured
ax.set_xscale("log", base=2)
ax.set_xticks(R + [128], ["4", "8", "16", "32", "128\n(full patch)"])
ax.set_xlabel("number of directions swapped (probe's top r; 128 = whole vector)")
ax.set_ylabel("fraction answering $v_2$")
ax.set_ylim(-0.02, 1.02)
ax.legend( loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "f14b_patch_rank.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("wrote f14a_patch_bars.png and f14b_patch_rank.png in", OUT)
