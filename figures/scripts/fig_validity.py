"""Figure: the property oracle reproduces real changes caused by side-chain edits. Data: data/validity_data.{npz,json} (export_validity.py).
Run: python fig_validity.py"""
import json, os
import numpy as np
from style import *
from matplotlib.colors import LogNorm
D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"); F = os.path.join(os.environ.get("KWW_PAPER_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "out")), "figs")
z = np.load(f"{D}/validity_data.npz"); J = json.load(open(f"{D}/validity_data.json"))
dy, dp = z["tg_dy"].astype(float), z["tg_dp"].astype(float)
nz = np.abs(dy) > 1e-9; sign_tg = float(np.mean(np.sign(dy[nz]) == np.sign(dp[nz])))
fig = plt.figure(figsize=(W2, 2.35))
gs = fig.add_gridspec(1, 3, width_ratios=[1.08, 1.0, 1.05], left=0.065, right=0.99, bottom=0.2, top=0.78, wspace=0.5)
# (a) density of measured vs predicted Tg change
ax = fig.add_subplot(gs[0]); L = 260
hb = ax.hexbin(dp, dy, gridsize=46, extent=(-L, L, -L, L), cmap="Blues", mincnt=1, linewidths=0.0, norm=LogNorm(vmin=1, vmax=300))
ax.plot([-L, L], [-L, L], color=C["warm"], lw=0.9, ls="--", zorder=3)
ax.axhline(0, color=C["muted"], lw=0.4); ax.axvline(0, color=C["muted"], lw=0.4)
ax.set_xlim(-L, L); ax.set_ylim(-L, L); ax.set_aspect("equal")
ax.set_xlabel("Predicted $T_g$ change (K)"); ax.set_ylabel("Measured $T_g$ change (K)")
ax.text(0.04, 0.96, f"$r$ = {J['r_tg']:.2f}\nsign agreement {J['sign_tg']:.2f}\n{J['n_tg']:,} one-edit pairs", transform=ax.transAxes, va="top", ha="left", fontsize=6.6, color=C["ink"])
cax = ax.inset_axes([0.05, 1.05, 0.5, 0.035]); cb = fig.colorbar(hb, cax=cax, orientation="horizontal"); cax.xaxis.set_ticks_position("top"); cax.xaxis.set_label_position("top"); cb.set_label("pairs per bin", fontsize=6.4, labelpad=1); cb.ax.tick_params(labelsize=6.4, length=1.5, width=0.4); cb.outline.set_linewidth(0.4)
panel_label(ax, "a", dx=-0.3, dy=1.12)
ax.set_ylabel("Measured $T_g$ change (K)", labelpad=1)
# (b) agreement vs size of the predicted change
ax = fig.add_subplot(gs[1]); ser = [("Tg", "$T_g$ (measured)", "#0B0B0B", "o"), ("gap", "Band gap (DFT)", "#6F6D68", "s"), ("ea", "Elec. affinity (DFT)", "#A8A59C", "^")]
for k, lab, col, mk in ser:
    b = J["bins"][k]; x = np.array([bb["lo"] if bb["lo"] > 0 else 0.5 for bb in b]) * np.sqrt(2) if False else np.array([(bb["lo"] * (bb["hi"] if bb["hi"] else 2 * bb["lo"])) ** 0.5 if bb["lo"] > 0 else 0.6 for bb in b])
    m = np.array([bb["mean"] for bb in b]); lo = np.array([bb["ci"][0] for bb in b]); hi = np.array([bb["ci"][1] for bb in b])
    ax.fill_between(x, lo, hi, color=col, alpha=0.12, lw=0)
    ax.plot(x, m, color=col, marker=mk, ms=3.6, mec="white", mew=0.5, label=lab)
ax.set_xscale("log", base=2); ax.set_xticks([0.6, 1.4, 2.8, 5.7, 11.3, 22.6]); ax.set_xticklabels(["<1", "1-2", "2-4", "4-8", "8-16", "16-32"], fontsize=6.4)
ax.axhline(0.5, color=C["muted"], lw=0.7, ls=":"); ax.text(27, 0.512, "chance", fontsize=6.0, color=C["ink2"], ha="right", va="bottom")
ax.set_xlim(0.5, 28); ax.set_ylim(0.45, 1.03); ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_xlabel("|Predicted change| (goal scales)"); ax.set_ylabel("Measured change has predicted sign")
ax.legend(loc="lower right", bbox_to_anchor=(1.02, 0.17), fontsize=6.0, handlelength=1.4, labelspacing=0.2, borderaxespad=0.1)
panel_label(ax, "b", dx=-0.27)
# (c) editor ranking of measured children
ax = fig.add_subplot(gs[2]); R = J["rank"]; ys = np.arange(len(R))[::-1]; LAB = ["Random child", "Graph, SFT", "Graph, RL", "Oracle, all\nchildren queried", "Qwen, SFT", "Qwen, RL"]
for y, r in zip(ys, R):
    nm = r["name"]; col = C["random"] if nm.startswith("Random") else C["graph"] if nm.startswith("Graph") else C["ink2"] if nm.startswith("Oracle") else C["qwen"]
    if r["ci"][0] is not None:
        ax.plot(r["ci"], [y, y], color=col, lw=1.6, solid_capstyle="round")
    ax.plot([r["v"]], [y], "o", color=col, ms=4.6, mec="white", mew=0.6, zorder=3)
    ax.text(r["v"] + (0.012 if r["ci"][1] is None else (r["ci"][1] - r["v"]) + 0.012), y, f"{r['v']:.3f}", va="center", ha="left", fontsize=6.4, color=C["ink"])
ax.axvline(R[0]["v"], color=C["random"], lw=0.8, ls=":"); ax.text(R[0]["v"] + 0.004, -0.75, "random child", fontsize=5.8, color=C["ink2"], ha="left", va="bottom")
LAB_ = None
ax.set_yticks(ys); ax.set_yticklabels(LAB, fontsize=6.3)
ax.set_xlim(0.40, 0.72); ax.set_xticks([0.4, 0.5, 0.6, 0.7]); ax.set_ylim(-0.9, len(R) - 0.4)
ax.set_xlabel("Top-ranked child: right $T_g$ direction"); panel_label(ax, "c", dx=-0.4)
fig.align_ylabels = None
savefig(fig, f"{F}/fig_validity.pdf", W2)
print("saved")
