"""Extra figures from data/extra.json (extra_analysis.py).  python make_extra_figs.py [sites goals queries ei searchcount]"""
import json, os, sys
from math import comb
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts"))
from style import *
from kwwjson import jpath
OUT = os.environ.get("KWW_PAPER_OUT", os.path.join(HERE, "out"))
FIG = f"{OUT}/figs"
X = json.load(open(jpath("extra.json"))) if os.path.exists(jpath("extra.json")) else None
ARM = [("random", "Random", C["random"]), ("gat", "Genetic algorithm", C["ga"]), ("bot", "Bayesian optimisation", C["bo"]),
       ("graph_drl", "Graph editor", C["graph"]), ("qwen_drl", "Qwen3-1.7B editor", C["qwen"])]


def top_legend(fig, ax, y=1.0, x=0.055, ncol=5):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(x, y), ncol=ncol, handlelength=1.5, columnspacing=1.1, borderpad=0.1)


def sites():
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.1), gridspec_kw=dict(wspace=0.3, left=0.06, right=0.985, bottom=0.2, top=0.8))
    ns = np.arange(1, 9)
    for ax, b in zip(axs, (5, 20, 40)):
        for k, nm, col in ARM:
            e = [X["by_sites"][str(n)][f"{k}|main"][str(b)] for n in ns]
            m = np.array([x["mean"][0] for x in e]); lo = np.array([x["lo"][0] for x in e]); hi = np.array([x["hi"][0] for x in e])
            ax.plot(ns, m, color=col, lw=1.3, marker="o", ms=2.6, label=nm, mec="white", mew=0.4)
            ax.fill_between(ns, lo, hi, color=col, alpha=0.14, lw=0)
        ax.set_xticks(ns); ax.set_xlabel("editable sites $n$"); ax.set_ylim(0, 0.95)
        ax.set_title(f"success$@{b}$", loc="left", fontsize=7.8)
    axs[0].set_ylabel("success$@B$")
    top_legend(fig, axs[0])
    for a, l in zip(axs, "abc"): panel_label(a, l, dx=-0.17)
    savefig(fig, f"{FIG}/fig_sites.pdf", W2)


GROUPS = [("Tg+Egc", "$T_g$\n$E_{gc}$"), ("Tg+Eea", "$T_g$\n$E_{ea}$"), ("Egc+Eea", "$E_{gc}$\n$E_{ea}$"), ("Tg+Egc+Eea", "all\nthree")]


def goals():
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.45), gridspec_kw=dict(wspace=0.28, left=0.06, right=0.985, bottom=0.27, top=0.8))
    arms = [a for a in ARM if a[0] in ("random", "gat", "bot", "qwen_drl")]
    labels = [g[1] for g in GROUPS] + ["fix\n1", "fix\n2"]
    for ax, (b, met) in zip(axs, ((5, "main"), (20, "main"), (5, "robust"))):
        w = 0.84 / len(arms)
        for kk, (k, nm, col) in enumerate(arms):
            vals = [X["by_goal"][g[0]][f"{k}|{met}"][str(b)]["mean"][0] for g in GROUPS] + [X["by_fix"][f][f"{k}|{met}"][str(b)]["mean"][0] for f in ("1", "2")]
            xs = np.arange(len(vals)) + (kk - (len(arms) - 1) / 2) * w
            ax.bar(xs, vals, w * 0.92, color=col, label=nm)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=6.2)
        ax.set_ylim(0, 0.95); ax.set_title(("robust " if met == "robust" else "") + f"success$@{b}$", loc="left", fontsize=7.8)
        ax.axvline(3.5, color=C["muted"], lw=0.5, ls=":")
    axs[0].set_ylabel("success$@B$")
    top_legend(fig, axs[0], ncol=4)
    for a, l in zip(axs, "abc"): panel_label(a, l, dx=-0.17)
    savefig(fig, f"{FIG}/fig_goals.pdf", W2)


def queries():
    fig, ax = plt.subplots(figsize=(W1, 2.45), gridspec_kw=dict(left=0.17, right=0.97, bottom=0.17, top=0.72))
    thr = ["0.25", "0.5", "0.7"]; xs = np.arange(3)
    top = 52
    for k, nm, col in ARM:
        qs = [X["queries"][k][t] for t in thr]
        yb = [q["B"] if q["B"] is not None else top for q in qs]
        ax.plot(xs, yb, color=col, lw=1.3, label=nm, zorder=2)
        for x, q, y in zip(xs, qs, yb):
            if q["B"] is not None:
                ax.plot([x, x], [q["lo"], min(q["hi"], top)], color=col, lw=2.4, alpha=0.28, solid_capstyle="round", zorder=1)
                ax.plot([x], [y], "o", color=col, mec="white", mew=0.5, ms=4.4, zorder=3)
            else:
                ax.plot([x], [y], "o", color="white", mec=col, mew=1.1, ms=4.4, zorder=3)
    ax.axhspan(40, 70, facecolor="none", edgecolor="none")
    ax.axhline(40, color=C["muted"], lw=0.6, ls=":"); ax.text(-0.2, 43, "not reached within 40", fontsize=5.6, color=C["ink2"], va="bottom", ha="left")
    ax.set_yscale("log"); ax.set_ylim(0.85, 70); ax.set_xlim(-0.25, 2.3)
    ax.set_yticks([1, 2, 5, 10, 20, 40]); ax.set_yticklabels(["1", "2", "5", "10", "20", "40"]); ax.minorticks_off()
    ax.set_xticks(xs); ax.set_xticklabels(["25%", "50%", "70%"])
    ax.set_xlabel("share of tasks solved"); ax.set_ylabel("oracle queries needed")
    q5 = X["queries"]["qwen_drl"]["0.5"]["B"]; qb = X["queries"]["bot"]["0.5"]["B"]
    ax.annotate("", xy=(1.0, q5 * 1.15), xytext=(1.0, qb * 0.88), arrowprops=dict(arrowstyle="<->", color=C["ink"], lw=0.7))
    ax.text(1.06, (q5 * qb) ** 0.5, f"{qb / q5:.0f}$\\times$ fewer\nqueries", fontsize=6.2, color=C["ink"], va="center")
    top_legend(fig, ax, ncol=2, x=0.12)
    savefig(fig, f"{FIG}/fig_queries.pdf", W1)


def ei():
    fig, axs = plt.subplots(1, 2, figsize=(W1, 2.0), gridspec_kw=dict(wspace=0.4, left=0.14, right=0.985, bottom=0.2, top=0.8))
    rs = np.arange(4)
    for ax, met in zip(axs, ("main", "robust")):
        for fam, col in (("qwen", C["qwen"]), ("graph", C["graph"])):
            for b, ls, mk in ((5, "-", "o"), (20, "--", "s")):
                e = [X["ei"][fam][str(r)][f"{met}|{b}"] for r in rs]
                m = np.array([x["mean"][0] for x in e])
                ax.plot(rs, m, color=col, ls=ls, lw=1.3, marker=mk, ms=3, mec="white", mew=0.4, label=f"{'Qwen' if fam == 'qwen' else 'graph'}, $B{{=}}{b}$")
        ax.set_xticks(rs); ax.set_xticklabels(["SFT", "1", "2", "3"]); ax.set_xlabel("expert-iteration round")
        ax.set_title(("robust " if met == "robust" else "") + "success", loc="left", fontsize=7.6)
    axs[0].set_ylabel("success$@B$")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.1, 1.0), ncol=4, handlelength=1.8, columnspacing=0.8, borderpad=0.1, fontsize=6.0)
    for a, l_ in zip(axs, "ab"): panel_label(a, l_, dx=-0.3)
    savefig(fig, f"{FIG}/fig_ei.pdf", W1)


def searchcount():
    fig, ax = plt.subplots(figsize=(W1, 2.2), gridspec_kw=dict(left=0.16, right=0.97, bottom=0.19, top=0.8))
    js = np.arange(1, 9)
    shades = {2: "#B8C0C9", 4: "#7C8794", 6: "#46515E", 8: "#0B0B0B"}
    for n in (2, 4, 6, 8):
        for m, ls in ((40, "-"), (19, "--")):
            y = [comb(n, j) * m ** j if j <= n else np.nan for j in js]
            ax.plot(js, y, color=shades[n], ls=ls, lw=1.2, marker="o" if m == 40 else None, ms=2.4, mec="white", mew=0.3)
    ax.set_yscale("log"); ax.set_ylim(5, 1e13); ax.set_xticks(js)
    ax.axhline(40, color=C["ink2"], lw=1.0, ls="--"); ax.text(8.2, 40 * 1.5, "40 queries", color=C["ink2"], fontsize=6.4, ha="right", va="bottom")
    ax.axvline(2, color=C["muted"], lw=0.6, ls=":"); ax.text(2.1, 3e11, "two-edit cap", fontsize=6.2, color=C["ink2"], ha="left")
    ax.set_xlabel("number of edits $j$"); ax.set_ylabel("edit sets $\\binom{n}{j}\\,m^{j}$")
    from matplotlib.lines import Line2D
    h = [Line2D([0], [0], color=shades[n], lw=1.4) for n in (2, 4, 6, 8)] + [Line2D([0], [0], color=C["ink"], ls="-", lw=1.2), Line2D([0], [0], color=C["ink"], ls="--", lw=1.2)]
    l = [f"$n={n}$" for n in (2, 4, 6, 8)] + ["$m=40$", "$m=19$"]
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.12, 1.0), ncol=6, handlelength=1.4, columnspacing=0.8, borderpad=0.1, fontsize=6.0)
    savefig(fig, f"{FIG}/fig_searchcount.pdf", W1)
    n, m = 4, 40
    n2 = comb(n, 1) * m + comb(n, 2) * m ** 2
    print("n=4,m=40: N1", comb(n, 1) * m, "N2", comb(n, 2) * m ** 2, "N<=2", n2, "40/N<=2 =", 40 / n2)


if __name__ == "__main__":
    for f in (sys.argv[1:] or ["sites", "goals", "queries", "ei", "searchcount"]):
        globals()[f](); print("done", f, flush=True)
