"""Figures 2-6 of the paper (efficiency, library, chains, robustness, two shifts) from data/results.json and the summaries data/{sixprop40,fused40}_summary.json.
Writes <out>/figs/*.pdf.  python make_figs.py [fig2 fig3 fig4 fig5 fig6]"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts"))
from style import *
from kwwjson import jpath
d = json.load(open(jpath("results.json")))
B = np.array(d["B"])
BOK = "bot" if "40|bot|n|main" in d["curves"] else "bo"
GAK = "gat" if "40|gat|n|main" in d["curves"] else "ga"
OUT = os.environ.get("KWW_PAPER_OUT", os.path.join(HERE, "out"))
FIG = f"{OUT}/figs"


def cv(lib, fam, K, m):
    k = f"{lib}|{fam}|{K}|{m}"
    if k not in d["curves"] and fam in ("bot", "gat"):
        k = f"{lib}|{fam[:-1]}|{K}|{m}"
    return d["curves"][k]


def line(ax, c, color, label=None, ls="-", lw=1.3, band=True, x=None, nmax=40):
    n = nmax
    x = B[:n] if x is None else x
    ax.plot(x, c["mean"][:n], color=color, ls=ls, lw=lw, label=label)
    if band:
        ax.fill_between(x, c["lo"][:n], c["hi"][:n], color=color, alpha=0.16, lw=0)


def logx(ax, hi=40):
    ax.set_xscale("log"); ax.set_xlim(1, hi)
    ax.set_xticks([1, 2, 5, 10, 20, 40]); ax.set_xticklabels(["1", "2", "5", "10", "20", "40"])
    ax.minorticks_off()


def fig2():
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.15), gridspec_kw=dict(wspace=0.32, left=0.06, right=0.985, bottom=0.17, top=0.82))
    sty = [("random", "random", C["random"], "-"), (GAK, "ga", C["ga"], "-"), (BOK, "bo", C["bo"], "-"),
           ("graph_drl", "graph_drl", C["graph"], "-"), ("qwen_drl", "qwen_drl", C["qwen"], "-")]
    names = {"random": "Random", "ga": "Genetic algorithm", "bo": "Bayesian optimisation", "graph_drl": "Graph editor", "qwen_drl": "Qwen3-1.7B editor"}
    for ax, m, ttl in ((axs[0], "main", "main oracle"), (axs[1], "robust", "held-out audit oracle")):
        for key, nm, col, ls in sty:
            line(ax, cv("40", key, "n", m), col, names[nm] if m == "main" else None, ls)
        logx(ax); ax.set_ylim(0, 0.82); ax.set_xlabel("oracle queries $B$"); ax.set_title(ttl, loc="left", fontsize=7.8)
        ax.set_yticks(np.arange(0, 0.81, 0.2))
    axs[0].set_ylabel("success$@B$"); axs[1].set_ylabel("robust success$@B$")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.055, 1.0), ncol=5, handlelength=1.5, columnspacing=1.1, borderpad=0.1)
    fig._claude_legend = True
    # (c) Claude on its 300 tasks
    ax = axs[2]; e = d["claude"]["n"]; bg = np.array(e["B"])
    oth = e["others"]
    for key, col, nm, ls in (("random|main", C["random"], "Random", "-"), (f"{GAK}|main", C["ga"], "Genetic algorithm", "-"), (f"{BOK}|main", C["bo"], "Bayesian opt.", "-"), ("graph_drl|main", C["graph"], "Graph editor", "-"), ("qwen_drl|main", C["qwen"], "Qwen3-1.7B editor", "-")):
        ax.plot(bg, oth[key]["mean"], color=col, ls=ls, lw=1.1, label=nm)
        ax.fill_between(bg, oth[key]["lo"], oth[key]["hi"], color=col, alpha=0.12, lw=0)
    ax.plot(bg, e["claude_main"]["mean"], color=C["claude"], lw=1.6, label="Claude Sonnet + feedback")
    ax.fill_between(bg, e["claude_main"]["lo"], e["claude_main"]["hi"], color=C["claude"], alpha=0.2, lw=0)
    ax.set_xscale("log"); ax.set_xlim(1, 40); ax.set_xticks([1, 2, 5, 10, 20, 40]); ax.set_xticklabels(["1", "2", "5", "10", "20", "40"]); ax.minorticks_off()
    ax.set_ylim(0, 0.82); ax.set_yticks(np.arange(0, 0.81, 0.2)); ax.set_xlabel("oracle queries $B$"); ax.set_title("same game with Claude (300 tasks)", loc="left", fontsize=7.8)
    hc, lc = ax.get_legend_handles_labels()
    for lg in list(fig.legends): lg.remove()
    from matplotlib.lines import Line2D
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.055, 1.0), ncol=5, handlelength=1.5, columnspacing=1.1, borderpad=0.1)
    axs[2].legend([Line2D([0], [0], color=C["claude"], lw=1.6)], ["Claude Sonnet + feedback"], loc="upper left", handlelength=1.5, borderpad=0.1, fontsize=6.2)
    for a, l_ in zip(axs, "abc"):
        panel_label(a, l_, dx=-0.17 if a is not axs[0] else -0.2)
    savefig(fig, f"{FIG}/fig_efficiency.pdf", W2)


def fig3():
    fig = plt.figure(figsize=(W2, 2.15))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.42, left=0.1, right=0.985, bottom=0.17, top=0.9)
    ax = fig.add_subplot(gs[0])
    rows = [("Random", "random"), ("Genetic alg.", GAK), ("Bayesian opt.", BOK), ("Graph, SFT", "graph_sft"), ("Graph, final", "graph_drl"), ("Qwen, SFT", "qwen_sft"), ("Qwen, final", "qwen_drl")]
    cols = [2, 5, 10, 20, 40]
    M = np.array([[d["diff_lib"][f"{k}|main"]["mean"][list(B).index(b)] for b in cols] for _, k in rows])
    LO = np.array([[d["diff_lib"][f"{k}|main"]["lo"][list(B).index(b)] for b in cols] for _, k in rows])
    im = ax.imshow(M, cmap="Blues", vmin=-0.01, vmax=0.1, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            sig = LO[i, j] > 0
            ax.text(j, i, f"{M[i, j]:+.2f}".replace("+0.00", "0.00").replace("-0.00", "0.00"), ha="center", va="center", fontsize=6.4, color="white" if M[i, j] > 0.06 else C["ink"], fontweight="bold" if sig else "normal")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows])
    ax.axhline(2.5, color="white", lw=2.2); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xlabel("oracle queries $B$"); ax.set_title("success gain, 40 vs 19 fragments", loc="left", fontsize=7.8)
    panel_label(ax, "a", dx=-0.42)
    # (b) curves
    ax = fig.add_subplot(gs[1])
    for lib, ls, lab in (("40", "-", "40 fragments"), ("19", "--", "19 fragments")):
        line(ax, cv(lib, "qwen_drl", "n", "main"), C["qwen"], f"editor, {lib}", ls, band=lib == "40")
        line(ax, cv(lib, BOK, "n", "main"), C["bo"], f"Bayes. opt., {lib}", ls, band=lib == "40")
    logx(ax); ax.set_ylim(0, 1.0); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8]); ax.set_xlabel("oracle queries $B$"); ax.set_ylabel("success$@B$"); ax.set_title("Qwen3-1.7B editor and search", loc="left", fontsize=7.8)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), ncol=2, handlelength=1.6, columnspacing=0.7, labelspacing=0.2, borderpad=0.1, fontsize=5.5)
    panel_label(ax, "b", dx=-0.25)
    # (c) lead over BO
    ax = fig.add_subplot(gs[2])
    for lib, ls, lab in (("40", "-", "40 fragments"), ("19", "--", "19 fragments")):
        gap = np.array(cv(lib, "qwen_drl", "n", "main")["mean"]) - np.array(cv(lib, BOK, "n", "main")["mean"])
        ax.plot(B[:40], gap[:40], color=C["qwen"], ls=ls, label=lab, lw=1.4)
    ax.fill_between(B[:40], (np.array(cv("19", "qwen_drl", "n", "main")["mean"]) - np.array(cv("19", BOK, "n", "main")["mean"]))[:40],
                    (np.array(cv("40", "qwen_drl", "n", "main")["mean"]) - np.array(cv("40", BOK, "n", "main")["mean"]))[:40], color=C["qwen"], alpha=0.14, lw=0)
    logx(ax); ax.set_ylim(0, 0.5); ax.set_xlabel("oracle queries $B$"); ax.set_ylabel("editor $-$ Bayesian opt."); ax.set_title("lead over search", loc="left", fontsize=7.8)
    ax.legend(loc="upper right", handlelength=1.8, labelspacing=0.2, borderpad=0.1)
    panel_label(ax, "c", dx=-0.25)
    savefig(fig, f"{FIG}/fig_library.pdf", W2)


def fig4():
    fig = plt.figure(figsize=(W2, 2.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 0.9, 1.25], wspace=0.5, left=0.08, right=0.995, bottom=0.27, top=0.9)
    ax = fig.add_subplot(gs[0])
    Ks = ["2", "3", "n"]; xs = np.arange(3); w = 0.2
    series = [("graph_sft", C["graph"], "Graph editor"), ("qwen_sft", C["qwen"], "Qwen3-1.7B editor"), (BOK, C["bo"], "Bayesian opt.")]
    for k, (fam, col, lab) in enumerate(series):
        vals = [cv("40", fam, K, "main")["mean"][list(B).index(20)] for K in Ks]
        lo = [cv("40", fam, K, "main")["lo"][list(B).index(20)] for K in Ks]; hi = [cv("40", fam, K, "main")["hi"][list(B).index(20)] for K in Ks]
        ax.bar(xs + (k - 1) * w, vals, w * 0.92, color=col, label=lab, yerr=[np.array(vals) - np.array(lo), np.array(hi) - np.array(vals)], error_kw=dict(lw=0.6, capsize=1.2))
    ax.set_xticks(xs); ax.set_xticklabels(["2", "3", "$n$ (all sites)"]); ax.set_xlabel("edit cap per chain"); ax.set_ylabel("success$@20$"); ax.set_ylim(0, 0.9)
    ax.legend(loc="upper left", ncol=1, handlelength=1.0, labelspacing=0.2, borderpad=0.1, fontsize=6.0, bbox_to_anchor=(0.0, 1.02))
    ax.set_title("longer chains", loc="left", fontsize=7.8); panel_label(ax, "a", dx=-0.28)
    ax = fig.add_subplot(gs[1])
    cats = ["1", "2", "3", "4+"]; cols = ["#E4E2DA", "#BBB7AA", "#847F70", "#3C3A34"]
    items = [("Qwen, 40 frag.", "40|qwen_drl"), ("graph, 40 frag.", "40|graph_drl"), ("Qwen, 19 frag.", "19|qwen_drl")]
    for r, (lab, key) in enumerate(items):
        sh = d["depth"][key]["first_success"]; left = 0
        for j, v in enumerate(sh):
            ax.barh(len(items) - 1 - r, v, left=left, color=cols[j], height=0.62, edgecolor="white", lw=0.5)
            if v > 0.07: ax.text(left + v / 2, len(items) - 1 - r, f"{100 * v:.0f}", ha="center", va="center", fontsize=6.2, color="white" if j >= 2 else C["ink"])
            left += v
    ax.set_yticks(range(len(items))); ax.set_yticklabels([i[0] for i in items][::-1]); ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "50", "100 %"])
    ax.set_xlabel("share of first solutions"); ax.set_title("solution depth", loc="left", fontsize=7.8)
    from matplotlib.patches import Patch
    ax.legend([Patch(color=c) for c in cols], cats, title="edits in solution", title_fontsize=6.5, loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=4, handlelength=0.9, columnspacing=0.8, fontsize=6.5, borderpad=0.1)
    ax.set_ylim(-0.5, 2.5); panel_label(ax, "b", dx=-0.62)
    ax = fig.add_subplot(gs[2])
    Bs = [5, 10, 20]; xs = np.arange(3); w = 0.19
    spec = [("qwen_dsft|dsft-z", C["qwen"], 1.0, "Qwen vs. plain"), ("qwen_dsft|dsft-c2", C["qwen"], 0.45, "Qwen vs. placebo"), ("graph_dsft|dsft-z", C["graph"], 1.0, "graph vs. plain"), ("graph_dsft|dsft-c2", C["graph"], 0.45, "graph vs. placebo")]
    for k, (key, col, al, lab) in enumerate(spec):
        c = d["deep_incr"][f"40|{key}|robust"]
        vals = np.array([c["mean"][list(B).index(b)] for b in Bs]); lo = np.array([c["lo"][list(B).index(b)] for b in Bs]); hi = np.array([c["hi"][list(B).index(b)] for b in Bs])
        ax.bar(xs + (k - 1.5) * w, vals, w * 0.92, color=col, alpha=al, label=lab, yerr=[vals - lo, hi - vals], error_kw=dict(lw=0.6, capsize=1.2))
    ax.axhline(0, color=C["ink"], lw=0.5); ax.set_xticks(xs); ax.set_xticklabels([str(b) for b in Bs]); ax.set_xlabel("oracle queries $B$"); ax.set_ylabel("gain in robust success")
    ax.legend(loc="upper right", ncol=2, handlelength=0.9, columnspacing=0.8, labelspacing=0.2, borderpad=0.1, fontsize=5.9)
    ax.set_ylim(-0.01, 0.1); ax.set_title("chain-aware training", loc="left", fontsize=7.8); panel_label(ax, "c", dx=-0.28)
    savefig(fig, f"{FIG}/fig_chains.pdf", W2)


def fig5():
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.0), gridspec_kw=dict(wspace=0.22, left=0.08, right=0.985, bottom=0.2, top=0.84))
    sty = [("graph_sft", C["graph"], "--", "graph, SFT"), ("graph_rl", C["graph"], "-", "graph, two-oracle RL"), ("qwen_sft", C["qwen"], "--", "Qwen3-1.7B, SFT"), ("qwen_rl", C["qwen"], "-", "Qwen3-1.7B, two-oracle RL"), (BOK, C["bo"], "-", "Bayesian opt.")]
    ax = axs[0]
    for fam, col, ls, lab in sty:
        line(ax, cv("40", fam, "n", "robust"), col, lab, ls, band=False)
    ax.set_ylabel("robust success$@B$"); ax.set_ylim(0, 0.65); logx(ax); ax.set_xlabel("oracle queries $B$"); ax.set_title("robust success", loc="left", fontsize=7.8)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=5, handlelength=2.0, columnspacing=1.2, borderpad=0.1)
    ax = axs[1]
    for fam, col, ls, lab in sty:
        m = np.array(cv("40", fam, "n", "main")["mean"]); r = np.array(cv("40", fam, "n", "robust")["mean"])
        ax.plot(B[:40], (r / m)[:40], color=col, ls=ls, lw=1.3)
    ax.set_ylabel("confirmed by audit oracle"); ax.set_ylim(0.4, 0.85); logx(ax); ax.set_xlabel("oracle queries $B$"); ax.set_title("share of solutions confirmed", loc="left", fontsize=7.8)
    ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8]); ax.set_yticklabels(["40%", "50%", "60%", "70%", "80%"])
    panel_label(axs[0], "a", dx=-0.17); panel_label(axs[1], "b", dx=-0.17)
    savefig(fig, f"{FIG}/fig_robust.pdf", W2)


def fig6():
    sets = [("sixprop40_summary.json", "six properties, request sets unseen in training"), ("fused40_summary.json", "fused-ring polymers, zero-shot")]
    sets = [(f, t) for f, t in sets if os.path.exists(jpath(f))]
    D = [json.load(open(jpath(f))) for f, _ in sets]
    n = len(sets) + 1
    fig = plt.figure(figsize=(W2, 2.2))
    gs = fig.add_gridspec(1, n, width_ratios=[1] * len(sets) + [0.9], wspace=0.32, left=0.06, right=0.985, bottom=0.17, top=0.8)
    axs = [fig.add_subplot(g) for g in gs]
    bx = np.arange(1, 41)
    names = {"random": "Random", "gat": "Genetic algorithm", "bot": "Bayesian optimisation", "graph": "Graph editor", "qwen": "Qwen3-1.7B editor"}
    cols = {"random": C["random"], "gat": C["ga"], "bot": C["bo"], "graph": C["graph"], "qwen": C["qwen"]}
    def curves(dd, m):
        c = dd["curves"]
        gk = "graph_drl" if f"graph_drl|{m}" in c else "graph_rl"; qk = "qwen_drl" if f"qwen_drl|{m}" in c else "qwen_rl"
        out = {"random": c.get(f"random|{m}"), "gat": c.get(f"gat|{m}") or c.get(f"ga|{m}"), "bot": c.get(f"bot|{m}") or c.get(f"bo|{m}"), "graph": c[f"{gk}|{m}"], "qwen": c[f"{qk}|{m}"]}
        return out
    for ax, dd, (f, ttl) in zip(axs, D, sets):
        cu = curves(dd, "main")
        for k in ("random", "gat", "bot", "graph", "qwen"):
            e = cu[k]
            if e is None: continue
            ax.plot(bx, e["mean"][:40], color=cols[k], lw=1.3, label=names[k])
            ax.fill_between(bx, e["lo"][:40], e["hi"][:40], color=cols[k], alpha=0.14, lw=0)
        ce = dd["claude"]["claude_main"]; bc = np.arange(1, len(ce["mean"]) + 1)
        ax.plot(bc, ce["mean"], color=C["claude"], lw=1.6, label="Claude Sonnet + feedback")
        ax.fill_between(bc, ce["lo"], ce["hi"], color=C["claude"], alpha=0.18, lw=0)
        logx(ax); ax.set_ylim(0, 0.85); ax.set_yticks(np.arange(0, 0.81, 0.2)); ax.set_xlabel("oracle queries $B$"); ax.set_title(ttl, loc="left", fontsize=7.4)
    axs[0].set_ylabel("success$@B$")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", bbox_to_anchor=(0.055, 1.0), ncol=6, handlelength=1.4, columnspacing=0.9, borderpad=0.1, fontsize=6.2)
    ax = axs[-1]; Bq = 5
    order = ["random", "gat", "bot", "claude", "graph", "qwen"]; colr = dict(cols, claude=C["claude"])
    nb = len(D); w = 0.84 / len(order)
    for kk, k in enumerate(order):
        vals = []
        for dd in D:
            if k == "claude": vals.append(dd["claude"]["claude_robust"]["mean"][Bq - 1])
            else: vals.append(curves(dd, "robust")[k]["mean"][Bq - 1])
        bars = ax.bar(np.arange(nb) + (kk - (len(order) - 1) / 2) * w, vals, w * 0.92, color=colr[k])
    ax.set_xticks(range(nb)); ax.set_xticklabels(["six properties" if "sixprop" in f else "fused rings" for f, _ in sets], fontsize=6.6)
    ax.set_xlim(-0.6, nb - 0.4); ax.set_ylabel("robust success$@5$"); ax.set_title("audit-confirmed, 5 queries", loc="left", fontsize=7.4)
    for a, l_ in zip(axs, "abc"[:n]):
        panel_label(a, l_, dx=-0.17)
    savefig(fig, f"{FIG}/fig_transfer.pdf", W2)


if __name__ == "__main__":
    todo = sys.argv[1:] or ["fig2", "fig3", "fig4", "fig5", "fig6"]
    for f in todo:
        globals()[f](); print("done", f, flush=True)
