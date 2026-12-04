"""Fig. 1: one real task end to end (task -> editor loop -> the real chain of edits with the predicted property values after each query).
Reads results/json/worked_example.json and data/overview_imgs/n{0..3}.png written by overview_prep.py."""
import os, sys, json
import numpy as np
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from style import plt, C, W2, savefig
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from kwwjson import jpath
ex = json.load(open(jpath("worked_example.json")))
imgs = [mpimg.imread(f"{HERE}/data/overview_imgs/n{k}.png") for k in range(4)]
H = 2.55
fig = plt.figure(figsize=(W2, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W2); ax.set_ylim(0, H); ax.axis("off")
BLUE, ORANGE, INK, INK2, MUT, GRID = C["qwen"], C["claude"], C["ink"], C["ink2"], C["muted"], C["grid"]
LIGHT = "#DCEAFB"
NAME = {"n_methylamide": "N-methylamide", "tolyl": "tolyl", "propyl": "propyl"}
prop_lab = {"Tg": "Tg (K)", "Eea": "Eea (eV)"}
rng = {"Tg": (250, 380), "Eea": (0.70, 1.40)}
fix = [ex["props"][x] for x in ex["fix"]]; keep = [ex["props"][x] for x in ex["keep"]]

def bar(x0, x1, y, p, value, hist=(), role=None, big=False, ticks=None, show_val=True, arrow=False):
    lo_r, hi_r = rng[p]; f = lambda v: x0 + (x1 - x0) * (v - lo_r) / (hi_r - lo_r)
    ax.add_patch(Rectangle((x0, y - 0.025), x1 - x0, 0.05, fc="white", ec="#B9B6AE", lw=0.5, zorder=1))
    wl, wh = ex["lo"][p], ex["hi"][p]
    ax.add_patch(Rectangle((f(wl), y - 0.05), f(wh) - f(wl), 0.10, fc="white", ec=BLUE, lw=1.0, zorder=2))
    if ticks:
        for tv in ticks:
            ax.plot([f(tv)] * 2, [y - 0.05, y - 0.075], color=MUT, lw=0.5, zorder=1)
            ax.text(f(tv), y - 0.095, f"{tv:g}", ha="center", va="top", fontsize=5.8, color=INK2)
    if len(hist) > 0:
        xs = [f(v) for v in list(hist) + [value]]
        ax.plot(xs, [y] * len(xs), color="#B9B6AE", lw=0.8, zorder=3)
        for v in hist: ax.add_patch(Circle((f(v), y), 0.022, fc="#B9B6AE", ec="white", lw=0.4, zorder=4))
    inside = wl <= value <= wh
    ax.add_patch(Circle((f(value), y), 0.04, fc=BLUE if inside else ORANGE, ec="white", lw=0.6, zorder=5))
    return f

# ------------------------------------------------------------------ (1) task card
ax.text(0.06, 2.50, "Task", fontsize=8, fontweight="bold", va="top", color=INK)
ax.text(0.40, 2.50, f"raise {fix[0]}, keep {keep[0]}", fontsize=7, va="top", color=INK2)
yT, yE = 2.17, 1.83
f = bar(0.62, 1.80, yT, "Tg", ex["parent_values"][0], ticks=[250, 300, 350])
f2 = bar(0.62, 1.80, yE, "Eea", ex["parent_values"][2], ticks=[0.8, 1.0, 1.2])
for p, y in (("Tg", yT), ("Eea", yE)):
    ax.text(0.06, y, prop_lab[p], fontsize=6.8, va="center", color=INK)
ax.annotate("", xy=(f(ex["lo"]["Tg"]) - 0.02, yT + 0.12), xytext=(f(ex["parent_values"][0]) + 0.02, yT + 0.12),
            arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.0, shrinkA=0, shrinkB=0, mutation_scale=7))
ax.text(1.90, yT, "fix: raise Tg\ninto the window", fontsize=6.2, color=ORANGE, ha="left", va="center", linespacing=1.15)
ax.text(1.90, yE, "keep: Eea stays\ninside its window", fontsize=6.2, color=BLUE, ha="left", va="center", linespacing=1.15)
yg = 1.55
ax.add_patch(Rectangle((0.06, yg - 0.03), 0.12, 0.06, fc="white", ec=BLUE, lw=1.0)); ax.text(0.21, yg, "target window", fontsize=6.0, va="center", color=INK2)
ax.add_patch(Circle((0.98, yg), 0.035, fc=BLUE, ec="white", lw=0.5)); ax.text(1.04, yg, "inside", fontsize=6.0, va="center", color=INK2)
ax.add_patch(Circle((1.36, yg), 0.035, fc=ORANGE, ec="white", lw=0.5)); ax.text(1.42, yg, "outside", fontsize=6.0, va="center", color=INK2)
ax.add_patch(Circle((1.80, yg), 0.022, fc="#B9B6AE", ec="white", lw=0.4)); ax.text(1.85, yg, "earlier", fontsize=6.0, va="center", color=INK2)
ax.text(2.30, yg, "values", fontsize=6.0, va="center", color=INK2, ha="right")

# ------------------------------------------------------------------ (2) editor loop (one horizontal line)
ax.text(2.78, 2.50, "Editor", fontsize=8, fontweight="bold", va="top", color=INK)
ax.text(3.22, 2.50, "chooses an edit, sees the oracle's answer, continues or stops", fontsize=7, va="top", color=INK2)
boxes = [("State", "parent, goal,\nvalues seen so far"), ("Editor", "picks (site, fragment)\nor STOP"), ("Edit", "replaces one side\nchain by a fragment"), ("Oracle query", "predicts Tg, Egc, Eea\n(costs one query)")]
bw, bh, gap, x0, yb = 0.86, 0.50, 0.15, 2.78, 1.80
for k, (t1, t2) in enumerate(boxes):
    x = x0 + k * (bw + gap)
    ax.add_patch(FancyBboxPatch((x, yb), bw, bh, boxstyle="round,pad=0,rounding_size=0.05", fc="white", ec=BLUE if k == 1 else MUT, lw=0.8 if k != 1 else 1.1))
    ax.text(x + bw / 2, yb + bh - 0.06, t1, fontsize=6.9, fontweight="bold", ha="center", va="top", color=INK)
    ax.text(x + bw / 2, yb + 0.20, t2, fontsize=6.0, ha="center", va="top", color=INK2, linespacing=1.15)
    if k < 3:
        ax.add_patch(FancyArrowPatch((x + bw + 0.01, yb + bh / 2), (x + bw + gap - 0.01, yb + bh / 2), arrowstyle="-|>", mutation_scale=7, color=INK2, lw=0.9))
xr = x0 + 3 * (bw + gap) + bw / 2; xl = x0 + bw / 2; yl = yb - 0.15
ax.plot([xr, xr], [yb, yl], color=INK2, lw=0.9); ax.plot([xr, xl], [yl, yl], color=INK2, lw=0.9)
ax.add_patch(FancyArrowPatch((xl, yl), (xl, yb - 0.005), arrowstyle="-|>", mutation_scale=7, color=INK2, lw=0.9, shrinkA=0, shrinkB=0))
ax.text((xr + xl) / 2, yl - 0.03, "the new values are fed back; repeat until STOP or the query budget is spent", fontsize=6.0, ha="center", va="top", color=INK2)

# ------------------------------------------------------------------ (3) the real chain
cw = 1.60; xs0 = [0.06 + k * (cw + 0.09) for k in range(4)]
titles = ["Parent", "Edit 1  (query 1)", "Edit 2  (query 2)", "Edit 3  (query 3): goal reached"]
imw, imh = 1.30, 0.81
for k in range(4):
    x = xs0[k]; nd = ex["nodes"][k]
    ax.text(x + 0.02, 1.35, titles[k], fontsize=7, fontweight="bold", va="center", color=BLUE if k == 3 else INK)
    ax.imshow(imgs[k], extent=(x + 0.02, x + 0.02 + imw, 0.50, 0.50 + imh), interpolation="none", zorder=1, aspect="auto")
    if k == 0:
        cap = f"numbers: the {ex['n_sites']} editable sites"
    else:
        e = nd["edit"]; cap = f"site {e['slot']}: {e['replaced']} → {NAME.get(e['fragment'], e['fragment'])}"
    ax.text(x + 0.02, 0.455, cap, fontsize=6.0, va="top", color=INK2)
    hist = {p: [ex["nodes"][m]["pb"][ex["props"].index(p)] for m in range(k)] for p in ("Tg", "Eea")}
    for p, y in (("Tg", 0.255), ("Eea", 0.085)):
        v = nd["pb"][ex["props"].index(p)]
        bar(x + 0.34, x + 1.26, y, p, v, hist=hist[p])
        ax.text(x + 0.02, y, "Tg" if p == "Tg" else "Eea", fontsize=6.3, va="center", color=INK)
        ax.text(x + 1.31, y, f"{v:.0f} K" if p == "Tg" else f"{v:.2f} eV", fontsize=6.3, va="center", color=INK2)
    if k < 3:
        ax.add_patch(FancyArrowPatch((x + cw - 0.05, 0.95), (x + cw + 0.075, 0.95), arrowstyle="-|>", mutation_scale=7, color=INK2, lw=0.9))
OUT = os.environ.get("KWW_PAPER_OUT", os.path.join(HERE, "out"))
savefig(fig, f"{OUT}/figs/fig_overview.pdf", W2)
print("saved", f"{OUT}/figs/fig_overview.pdf")
