"""Schematic of the swap-patching experiment (donor run + patch). Writes report/figs/f17_patch.png.
    python3 report/fig_patch.py
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).parent / "figs"
COL = {"f": "#eeeeee", "k": "#9ecae1", "v": "#fdae6b", "Q": "#bcbddc"}
DONOR = "#d62728"

clean = [("f", "f"), ("k", "$k$"), ("v", "$v$"), ("f", "f"), ("k", "$k_2$"), ("v", "$v_2$"), ("f", "f"), ("Q", "QRY"), ("k", "$k$")]
donor = [("f", "f"), ("k", "$k_2$"), ("v", "$v$"), ("f", "f"), ("k", "$k$"), ("v", "$v_2$"), ("f", "f"), ("Q", "QRY"), ("k", "$k$")]
pos = ["", "$p$", "$p{+}1$", "", "$q$", "$q{+}1$", "", "", "255"]
P1, Q1 = 2, 5                      # value positions that get patched
W, H = 0.9, 0.62                   # cell size
Y = {"clean": 4.2, "donor": 2.6, "patched": 0.6}


def row(ax, y, cells, tags=None, edge=None):
    for i, (t, lab) in enumerate(cells):
        ec, lw = (edge[i], 2.2) if edge and edge[i] else ("k", 0.5)
        ax.add_patch(Rectangle((i, y), W, H, facecolor=COL[t], edgecolor=ec, lw=lw))
        ax.text(i + W / 2, y + H / 2, lab, ha="center", va="center", fontsize=10)
        if tags and tags.get(i):
            ax.text(i + W / 2, y - 0.2, tags[i], ha="center", va="center", fontsize=8, color=tags.get("c", "k"), zorder=5,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.5))


fig, ax = plt.subplots(figsize=(8.6, 4.3))
ax.axis("off")
ax.set_xlim(-3.1, 11.6)
ax.set_ylim(-0.25, 5.25)

for i, s in enumerate(pos):
    ax.text(i + W / 2, Y["clean"] + H + 0.18, s, ha="center", fontsize=8, color="#444")

ax.text(-0.25, Y["clean"] + H / 2, "clean input\n(answer $v$)", ha="right", va="center", fontsize=9)
row(ax, Y["clean"], clean, {P1: "tag $k$", Q1: "tag $k_2$"})

ax.text(-0.25, Y["donor"] + H / 2, "donor input\n($k \\leftrightarrow k_2$ at $p$, $q$)", ha="right", va="center", fontsize=9)
row(ax, Y["donor"], donor, {P1: "tag $k_2$", Q1: "tag $k$", "c": DONOR}, edge=[DONOR if i in (1, 4) else None for i in range(9)])

patched = [(t, "$h$") for t, _ in clean]
patched[P1] = ("v", r"$\tilde h$")
patched[Q1] = ("v", r"$\tilde h$")
ax.text(-0.25, Y["patched"] + H / 2, "block-1 output\nfed to block 2", ha="right", va="center", fontsize=9)
row(ax, Y["patched"], patched, {P1: "tag $k_2$", Q1: "tag $k$", "c": DONOR},
    edge=[DONOR if i in (P1, Q1) else None for i in range(9)])

KEYC = "#08519c"                   # the two keys trade places between the clean and the donor input
for a, b in ((1, 4), (4, 1)):
    ax.annotate("", xy=(b + W / 2, Y["donor"] + H + 0.06), xytext=(a + W / 2, Y["clean"] - 0.06),
                arrowprops=dict(arrowstyle="-|>", color=KEYC, lw=1.4, shrinkA=0, shrinkB=0))
ax.text(2.95, (Y["clean"] + Y["donor"] + H) / 2 + 0.02, "swap", ha="center", va="center", fontsize=8.5,
        color=KEYC, bbox=dict(facecolor="white", edgecolor="none", pad=1))

for i in (P1, Q1):                 # donor's block-1 vectors move down into the patched row
    ax.annotate("", xy=(i + W / 2, Y["patched"] + H + 0.05), xytext=(i + W / 2, Y["donor"] - 0.38),
                arrowprops=dict(arrowstyle="-|>", color=DONOR, lw=1.6))
ax.text(Q1 + W + 0.15, (Y["donor"] + Y["patched"] + H) / 2 - 0.15,
        "block 1 on donor,\nkeep only these\ntwo vectors", fontsize=8, color=DONOR, va="center")

x0 = 8 + W                         # last position -> block 2 -> answer
ax.annotate("", xy=(x0 + 0.85, Y["patched"] + H / 2), xytext=(x0 + 0.05, Y["patched"] + H / 2),
            arrowprops=dict(arrowstyle="-|>", lw=1.4))
ax.text(x0 + 0.95, Y["patched"] + H / 2,
        "block 2 at the last\nposition, query $k$:\n"
        "reads tags $\\Rightarrow$ $v_2$ (swap)\nignores tags $\\Rightarrow$ $v$",
        va="center", fontsize=8.5)
ax.text(4.5 * 1.0, Y["patched"] - 0.55,
        "$h$ = clean block-1 output (all other positions, including the keys and the query)",
        ha="center", fontsize=8, color="#444")

fig.tight_layout()
OUT.mkdir(exist_ok=True)
fig.savefig(OUT / "f17_patch.png", dpi=200)
print("wrote", OUT / "f17_patch.png")
