"""Figures for report/project_report.pdf. Read-only on results/. Run from the repo root:
    python3 report/make_figures.py
"""
import csv, json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

sys.path.insert(0, ".")
OUT = Path("report/figs"); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
C = {"learned": "#8c564b", "rope": "#9467bd", "alibi": "#1f77b4", "nope": "#7f7f7f",
     "B12": "#1f77b4", "B1": "#ff7f0e", "N": "#7f7f7f", "B2": "#2ca02c", "B1+P2": "#d62728"}

def rows(p): return list(csv.DictReader(open(p)))
def V(r): return min(float(r["A8"]), float(r["A16"]), float(r["A32"]))
def escaped(rs):
    v = [V(r) for r in rs]
    for i, x in enumerate(v):
        if x >= 0.9 and (i + 1 == len(v) or v[i + 1] >= 0.9): return int(rs[i]["step"])
    return None
def save(fig, name): fig.tight_layout(); fig.savefig(OUT / name, dpi=170); plt.close(fig)

# ---------- F1 task layout ----------
fig, ax = plt.subplots(figsize=(9, 2.3)); ax.axis("off")
cells = [("F", "f")] * 3 + [("k", "k3"), ("v", "v3")] + [("F", "f")] * 2 + [("k", "k*"), ("v", "v*")] + [("F", "f")] * 2 + \
        [("k", "k5"), ("v", "v5")] + [("F", "f")] * 3 + [("Q", "QRY"), ("k", "k*")]
col = {"F": "#eeeeee", "k": "#9ecae1", "v": "#fdae6b", "Q": "#bcbddc"}
for i, (t, lab) in enumerate(cells):
    ax.add_patch(Rectangle((i, 0), 0.95, 1, color=col[t], ec="k", lw=0.5))
    ax.text(i + 0.47, 0.5, lab, ha="center", va="center", fontsize=8)
n = len(cells)
ax.annotate("", xy=(7.5, 1.35), xytext=(n - 0.5, 1.35), arrowprops=dict(arrowstyle="<->"))
ax.text((7.5 + n - 0.5) / 2, 1.5, "distance d (target key -> query key)", ha="center")
ax.text(7.5, -0.35, "target key at p = T-1-d", ha="center", fontsize=8)
ax.text(8.5, -0.75, "target value at p+1 (block 2 must read here)", ha="center", fontsize=8)
ax.text(n - 0.5, -0.35, "pos T-1: loss read here", ha="center", fontsize=8)
ax.text(0, 1.5, "... positions 0 .. T-1 (T = 256)", fontsize=8)
ax.set_xlim(-0.5, n + 0.5); ax.set_ylim(-1, 1.9)
save(fig, "f01_task.png")

# ---------- F2 circuit diagram ----------
# Concrete example: arrows show information flow (source -> destination). Block 1 above the
# tokens (each value copies its preceding key = its tag), block 2 below (query key k7 matches
# the tag k7 and copies v7 to the last position).
fig, ax = plt.subplots(figsize=(9, 3.6)); ax.axis("off")
toks = [("F", "f"), ("k", "k3"), ("v", "v3"), ("F", "f"), ("k", "k7"), ("v", "v7"), ("F", "f"),
        ("k", "k5"), ("v", "v5"), ("F", "f"), ("Q", "QRY"), ("k", "k7")]
col = {"F": "#eeeeee", "k": "#9ecae1", "v": "#fdae6b", "Q": "#bcbddc"}
B1, B2 = "#2171b5", "#d94801"
for i, (t, lab) in enumerate(toks):
    ax.add_patch(Rectangle((i, 0), 0.9, 0.8, fc=col[t], ec="k", lw=0.6))
    ax.text(i + 0.45, 0.4, lab, ha="center", va="center", fontsize=10)
last = len(toks) - 1
for kpos, name in ((1, "k3"), (4, "k7"), (7, "k5")):   # block 1: key -> next position (its value)
    ax.annotate("", xy=(kpos + 1.3, 0.82), xytext=(kpos + 0.6, 0.82),
                arrowprops=dict(arrowstyle="->", color=B1, lw=1.6, connectionstyle="arc3,rad=-0.6"))
    ax.text(kpos + 1.45, 1.35, f"tag: {name}", ha="center", fontsize=9, color=B1)
ax.text(0, 2.0, "Block 1 (previous-token head): each value position copies the key just before it.\n"
        "The copy stored at the value position is its tag.", fontsize=9, color=B1, va="center")
ax.annotate("", xy=(last + 0.45, -0.02), xytext=(5.45, -0.02),   # block 2: v7 -> last position
            arrowprops=dict(arrowstyle="->", color=B2, lw=1.8, connectionstyle="arc3,rad=0.25"))
ax.text(last + 1.05, 0.4, "-> predict v7", va="center", fontsize=10, fontweight="bold")
ax.text(0, -1.45, "Block 2 (retrieval / induction head), at the last position: the query k7 matches\n"
        "the value whose tag is k7, and copies v7 to the last position, where the output is read.",
        fontsize=9, color=B2, va="center")
ax.set_xlim(-0.2, last + 2.6); ax.set_ylim(-1.9, 2.4)
save(fig, "f02_circuit.png")

# ---------- F3 timeline ----------
def box(x, y, w, h, t, c="#f7f7f7"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=c, ec="k", lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
fig, ax = plt.subplots(figsize=(9, 3.4)); ax.axis("off")
steps = [("Plan + code\nOct 25-29", "#f0f0f0"), ("lr pilot\n16 runs, seed 100", "#f0f0f0"), ("FREEZE v1\nprereg-v1 b82253f\nOct 30", "#c7e9c0"),
         ("v1 main runs\n6 of 12 on mps", "#f0f0f0"), ("Diagnosis\nexploratory runs,\nattention probe", "#fdd0a2"),
         ("FREEZE v2\nprereg-v2 0cd7c5f\nNov 4 (+ amend 1)", "#c7e9c0"), ("v2: 32 runs\nColab T4", "#f0f0f0"),
         ("Patching plan\nfrozen fc4846b\nNov 7", "#c7e9c0"), ("v1 close-out\namend 1, 6 runs\nNov 8-9", "#c7e9c0"),
         ("FREEZE v3\nprereg-v3 296ced1\nNov 10", "#c7e9c0"), ("grad-at-init note\n9b11e0a (pre-result)", "#fdd0a2"), ("v3: 8 runs\nresult Nov 11", "#f0f0f0")]
for i, (t, c) in enumerate(steps):
    x, y = (i % 6) * 1.55, 1.3 if i < 6 else 0
    box(x, y, 1.4, 0.9, t, c)
    if i % 6: ax.annotate("", xy=(x, y + 0.45), xytext=(x - 0.15, y + 0.45), arrowprops=dict(arrowstyle="->"))
ax.text(9.15, 1.2, "row 1 continues in row 2", fontsize=7, ha="right", va="top")
ax.text(0, -0.35, "green = frozen preregistration / plan (git tag or commit before the runs); orange = exploratory", fontsize=8)
ax.set_xlim(-0.1, 9.2); ax.set_ylim(-0.5, 2.3)
save(fig, "f03_timeline.png")

# ---------- F4 lr pilot heatmap ----------
lrs = ["1e-4", "3e-4", "1e-3", "3e-3"]
pil = np.array([[0.165, 0.201, 0.230, 0.014], [0.174, 0.229, 0.193, 0.035], [0.990, 0.947, 0.377, 0.278], [0.341, 0.340, 0.197, 0.010]])
fig, ax = plt.subplots(figsize=(4.6, 2.6))
im = ax.imshow(pil, cmap="viridis", vmin=0, vmax=1)
ax.set_xticks(range(4), lrs); ax.set_yticks(range(4), ["learned", "RoPE", "ALiBi", "NoPE"]); ax.set_xlabel("peak lr")
for i in range(4):
    for j in range(4): ax.text(j, i, f"{pil[i, j]:.3f}", ha="center", va="center", color="w" if pil[i, j] < 0.6 else "k", fontsize=8)
ax.add_patch(Rectangle((0.5, -0.5), 1, 4, fill=False, ec="r", lw=2))
ax.set_title("lr pilot: min A(8,16,32), seed 100, 4k steps (red = chosen)")
fig.colorbar(im, ax=ax, fraction=0.04); save(fig, "f04_lr_pilot.png")

# ---------- F5 v1 dot plot ----------
fig, ax = plt.subplots(figsize=(5.5, 3))
for i, m in enumerate(("learned", "rope", "alibi", "nope")):
    for s in (0, 1, 2):
        f = json.load(open(f"results/runs/{m}_seed{s}/final.json"))
        mk = "o" if f["device"] == "mps" else "s"
        ax.scatter(i + (s - 1) * 0.12, f["min_short_A"], marker=mk, color=C[m], s=40, edgecolor="k", zorder=3)
        ax.text(i + (s - 1) * 0.12 + 0.04, f["min_short_A"] + 0.02, str(s), fontsize=7)
ax.axhline(0.9, color="k", lw=0.8, ls="--"); ax.text(3.35, 0.91, "failure rule 0.90", fontsize=7)
ax.set_xticks(range(4), ["learned", "RoPE", "ALiBi", "NoPE"]); ax.set_ylim(0, 1.05)
ax.set_ylabel("final min A(8,16,32), 1,000 test ex."); ax.set_title("v1: all 12 main runs (circle = mps, square = cuda; label = seed)")
save(fig, "f05_v1_final.png")

# ---------- F6 v1 training curves ----------
fig, axes = plt.subplots(1, 4, figsize=(10, 2.6), sharey=True)
for ax, m in zip(axes, ("learned", "rope", "alibi", "nope")):
    for s, ls in zip((0, 1, 2), ("-", "--", ":")):
        r = rows(f"results/runs/{m}_seed{s}/log.csv")
        ax.plot([int(x["step"]) for x in r], [V(x) for x in r], ls, color=C[m], lw=1, label=f"seed {s}")
    ax.axhline(0.9, color="k", lw=0.5); ax.set_title(m); ax.set_xlabel("step")
axes[0].set_ylabel("validation V(s) = min A(8,16,32)"); axes[0].legend(fontsize=7)
save(fig, "f06_experiment1_curves.png")

# ---------- F16 curriculum ----------
from src.data import curriculum_dmax
fig, ax = plt.subplots(figsize=(4, 2.2))
t = np.arange(0, 30001, 100); ax.plot(t, [curriculum_dmax(x, 30000) for x in t])
ax.set_xlabel("step"); ax.set_ylabel("d_max(t)"); ax.set_title("curriculum: d ~ U[3, d_max(t)]")
save(fig, "f16_curriculum.png")

# ---------- F7 exploratory diagnostics ----------
ex = [("RoPE fixed32 (s200)", "rope_fixed32_seed200"), ("RoPE fixed32 n<=8", "rope_fixed32_nmax8_seed201"),
      ("RoPE fixed32 n<=8 lr1e-3", "rope_fixed32_nmax8_lr1e-3_seed201"), ("RoPE+ALiBi blk1", "rope_alibi1_fixed32_nmax8_seed201"),
      ("RoPE+ALiBi blk2", "rope_alibi2_fixed32_nmax8_seed201"), ("ALiBi fixed32 n<=8", "alibi_fixed32_nmax8_seed201"),
      ("RoPE 3 layers", "rope_3L_fixed32_nmax8_seed201"), ("NoPE 3 layers", "nope_3L_fixed32_nmax8_seed201"),
      ("RoPE T=64", "rope_T64_fixed32_nmax8_seed202"), ("NoPE T=64", "nope_T64_fixed32_nmax8_seed202"),
      ("learned T=64", "learned_T64_fixed32_nmax8_seed202"), ("RoPE 90k steps (full)", "rope_90k_ramp9k_seed203"),
      ("RoPE lr1e-3 30k (full)", "pilot/rope_lr1e-3_seed204"), ("ALiBi b1-only 30k s210", "pilot/alibi_b1_seed210"),
      ("ALiBi b1-only 30k s211", "pilot/alibi_b1_seed211"), ("ALiBi 30k s212", "pilot/alibi_seed212")]
fig, ax = plt.subplots(figsize=(9, 4))
y = np.arange(len(ex))
for k, (dd, c) in enumerate((("8", "#4292c6"), ("16", "#6baed6"), ("32", "#c6dbef"))):
    vals = [json.load(open(f"results/exploratory/{p}/final.json"))["final_A"][dd] for _, p in ex]
    ax.barh(y + (k - 1) * 0.27, vals, 0.27, color=c, label=f"A({dd})")
ax.axvline(0.9, color="k", ls="--", lw=0.8); ax.set_yticks(y, [a for a, _ in ex]); ax.invert_yaxis()
ax.set_xlabel("final accuracy, n = 8"); ax.legend(fontsize=7, loc="lower right"); ax.set_title("Exploratory diagnostic runs (single runs, labeled exploratory)")
save(fig, "f07_exploratory.png")

# ---------- F8 acc by n ----------
fig, ax = plt.subplots(figsize=(4, 2.6))
nn = [2, 4, 8, 16, 32]
for dd, vals in (("8", [.950, .855, .673, .482, .287]), ("16", [.929, .851, .641, .451, .276]), ("32", [.912, .773, .519, .278, .113])):
    ax.plot(nn, vals, "o-", label=f"d = {dd}")
ax.set_xscale("log", base=2); ax.set_xticks(nn, nn); ax.axhline(0.9, color="k", lw=0.5, ls="--")
ax.set_xlabel("number of pairs n"); ax.set_ylabel("accuracy"); ax.legend(fontsize=7); ax.set_title("RoPE fixed32 (seed 200): crowding")
save(fig, "f08_acc_by_n.png")

# ---------- F9 attention probe ----------
models = ["ALiBi s0", "RoPE fixed", "RoPE s0", "NoPE s0", "learned s0"]
prev1 = [0.704, 0.041, 0.063, 0.018, 0.018]
tgt2 = [0.971, 0.560, 0.126, 0.004, 0.002]
fig, ax = plt.subplots(figsize=(5.5, 2.6)); x = np.arange(5)
ax.bar(x - 0.2, prev1, 0.4, label="block 1: max head mass on previous token", color="#9ecae1")
ax.bar(x + 0.2, tgt2, 0.4, label="block 2: max head mass on target value", color="#fdae6b")
ax.set_xticks(x, models); ax.set_ylabel("attention mass"); ax.legend(fontsize=7); ax.set_title("Attention patterns (n=8, d=32), best head per block")
save(fig, "f09_probe.png")

# ---------- F10 ALiBi vs P2 bias ----------
import torch
from src.attention import alibi_slopes
from scripts.experiment3_init_check import build
m = alibi_slopes(4); perm = build("alibi_b1_perm2", 300).perm
fig, axes = plt.subplots(1, 2, figsize=(9, 2.6), sharey=True)
dist = np.arange(256)
for ax, h in zip(axes, (0, 1)):
    ax.plot(dist, -m[h].item() * dist, label="ALiBi: -m(i-j)", color=C["B12"])
    ax.plot(dist, -m[h].item() * perm[h].numpy(), ".", ms=2, label="P2: -m sigma(i-j)", color=C["B1+P2"])
    ax.set_title(f"block-2 bias in row 255, head {h+1} (m = 1/{int(1/m[h])}), seed 300"); ax.set_xlabel("distance i - j")
axes[0].set_ylabel("bias"); axes[0].legend(fontsize=7); axes[0].set_ylim(-66, 2)
save(fig, "f10_bias_perm.png")

# ---------- F11 KM ----------
SEEDS = range(300, 308)
def arm_rows(lab, s):
    if lab == "B1+P2": return rows(f"results/exploratory/v3/runs/alibi_b1_perm2_seed{s}/log.csv")
    mech = {"B12": "alibi", "B1": "alibi_b1", "N": "nope", "B2": "alibi_b2"}[lab]
    return rows(f"results/exploratory/v2/runs/{mech}_seed{s}/log.csv")
from scripts.experiment2_analysis import kaplan_meier
fig, ax = plt.subplots(figsize=(6, 3.4))
for k, lab in enumerate(("B12", "B1", "N", "B2", "B1+P2")):
    c = kaplan_meier([escaped(arm_rows(lab, s)) for s in SEEDS])
    xs, ys = [p[0] for p in c] + [30000], [p[1] for p in c] + [c[-1][1]]
    off = [0, 0.012, 0.024, 0.036, -0.012][k]
    ax.step(xs, np.array(ys) + off, where="post", label=lab, color=C[lab], lw=1.6)
ax.set(xlabel="training step", ylabel="fraction not yet escaped", ylim=(-0.05, 1.08))
ax.set_title("Escape (Kaplan-Meier, 8 seeds/arm, censored at 30k)\nlines at 1.0 offset slightly so all are visible")
ax.legend(fontsize=7, loc="center right"); save(fig, "f11_km.png")

# ---------- F12 per-seed curves ----------
fig, axes = plt.subplots(2, 4, figsize=(11, 4.6), sharex=True, sharey=True)
for ax, s in zip(axes.flat, SEEDS):
    for lab, lw in (("N", 0.6), ("B2", 0.6), ("B1", 1.0), ("B1+P2", 1.0), ("B12", 1.2)):
        r = arm_rows(lab, s)
        ax.plot([int(x["step"]) for x in r], [V(x) for x in r], color=C[lab], lw=lw, label=lab)
    ax.axhline(0.9, color="k", lw=0.5); ax.set_title(f"seed {s}")
axes[0, 0].legend(fontsize=6); fig.supxlabel("step"); fig.supylabel("validation V(s)")
save(fig, "f12_seed_curves.png")

# ---------- F14 patching ----------
pat = {}
for line in open("results/exploratory/v2_analysis/tag_ablation.txt").read().splitlines()[1:]:
    parts = line.split(); s = int(parts[0].split("seed")[1]); d = {}
    for i in range(2, len(parts), 2):
        a, b = parts[i + 1].split("/"); d[parts[i]] = (float(a), float(b))
    pat[s] = d
ss = sorted(pat); x = np.arange(len(ss))
fig, axes = plt.subplots(1, 2, figsize=(10, 2.9))
ax = axes[0]
ax.bar(x - 0.3, [pat[s]["clean"][0] for s in ss], 0.2, label="clean acc", color="#cccccc")
ax.bar(x - 0.1, [pat[s]["tag_r16"][0] for s in ss], 0.2, label="tag r=16 acc", color="#08519c")
ax.bar(x + 0.1, [pat[s]["rand_r16"][0] for s in ss], 0.2, label="random r=16 acc", color="#9ecae1")
ax.bar(x + 0.3, [pat[s]["tag_r16"][1] for s in ss], 0.2, label="tag r=16 swap", color="#e6550d")
ax.scatter(x + 0.3, [pat[s]["full"][1] for s in ss], marker="*", color="k", zorder=3, label="full patch swap")
ax.axhline(0.5, color="r", lw=0.6, ls=":"); ax.set_xticks(x, ss, fontsize=7); ax.set_title("Swap patching on escaped B12 models (r = 16)")
ax.legend(fontsize=6, ncol=2); ax.set_ylim(0, 1.15)
ax = axes[1]
for s in ss:
    ax.plot([4, 8, 16, 32], [pat[s][f"tag_r{r}"][1] for r in (4, 8, 16, 32)], "o-", ms=3, label=str(s))
ax.set_xscale("log", base=2); ax.set_xticks([4, 8, 16, 32], [4, 8, 16, 32]); ax.axhline(0.5, color="r", lw=0.6, ls=":")
ax.set_xlabel("rank r of tag subspace"); ax.set_ylabel("swap rate"); ax.legend(fontsize=6, ncol=2); ax.set_title("tag-subspace swap rate vs rank")
save(fig, "f14_patching.png")

# ---------- F15 gradient p_t ----------
dist = torch.arange(3, 17) - 1
al = [torch.softmax(-m[h] * torch.arange(256).float(), -1)[dist].mean().item() * 256 for h in range(4)]
p2 = np.array([[torch.softmax(-m[h] * build("alibi_b1_perm2", s).perm[h].float(), -1)[dist].mean().item() * 256 for h in range(4)] for s in SEEDS])
fig, ax = plt.subplots(figsize=(5.5, 2.7)); x = np.arange(4)
ax.bar(x - 0.2, al, 0.4, color=C["B12"], label="ALiBi (B12)")
ax.bar(x + 0.2, p2.mean(0), 0.4, color=C["B1+P2"], alpha=0.6, label="P2 (mean of 8 seeds)")
for s in range(8): ax.scatter(x + 0.2, p2[s], color=C["B1+P2"], s=8, zorder=3)
ax.axhline(1, color="k", ls="--", lw=0.8, label="uniform / B1 / NoPE")
ax.set_xticks(x, ["h1 (1/4)", "h2 (1/16)", "h3 (1/64)", "h4 (1/256)"]); ax.set_ylabel("p_t x 256")
ax.set_title("Attention on target at init, d in [3,16] (bias only)"); ax.legend(fontsize=7)
save(fig, "f15_grad_pt.png")
print("figures:", sorted(p.name for p in OUT.iterdir()))
