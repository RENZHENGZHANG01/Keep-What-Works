"""Appendix tables from data/results.json: full success tables with 95% intervals for both libraries, and the edit-cap table."""
import json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts")); from kwwjson import jpath
OUT = os.environ.get("KWW_PAPER_OUT", os.path.join(HERE, "out"))
d = json.load(open(jpath("results.json"))); B = d["B"]
BS = (2, 5, 10, 20, 40)
BOK = "bot" if "40|bot|n|main" in d["curves"] else "bo"; GAK = "gat" if "40|gat|n|main" in d["curves"] else "ga"
ARMS = [("Random", "random"), ("Genetic algorithm", GAK), ("Bayesian optimisation", BOK), None,
        ("Graph, SFT", "graph_sft"), ("Graph, long-chain SFT", "graph_dsft"), ("Graph, two-oracle RL", "graph_rl"), ("Graph, long-chain + RL", "graph_drl"), None,
        ("Qwen3-1.7B, SFT", "qwen_sft"), ("Qwen3-1.7B, long-chain SFT", "qwen_dsft"), ("Qwen3-1.7B, two-oracle RL", "qwen_rl"), ("Qwen3-1.7B, long-chain + RL", "qwen_drl")]


def c(lib, fam, K, m, b):
    e = d["curves"].get(f"{lib}|{fam}|{K}|{m}")
    if e is None: return "--"
    i = B.index(b)
    return f"{e['mean'][i]:.3f} \\scriptsize[{e['lo'][i]:.3f},{e['hi'][i]:.3f}]"


def full(lib, K, out):
    L = ["\\begin{tabular}{@{}l" + "c" * len(BS) + "@{}}", "\\toprule", "Method & " + " & ".join(f"$B={b}$" for b in BS) + "\\\\"]
    for m, nm in (("main", "main oracle"), ("robust", "robust (main and audit oracle)")):
        L += ["\\midrule", f"\\multicolumn{{{len(BS)+1}}}{{@{{}}l}}{{\\textit{{{nm}}}}}\\\\"]
        for a in ARMS:
            if a is None: L.append("\\addlinespace[2pt]"); continue
            L.append(a[0] + " & " + " & ".join(c(lib, a[1], K, m, b) for b in BS) + "\\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(f"{OUT}/tables/{out}.tex", "w").write("\n".join(L) + "\n")


full("40", "n", "tab_full40"); full("19", "n", "tab_full19")
# edit cap table, 40 fragments, success@20 and @5
L = ["\\begin{tabular}{@{}lcccccc@{}}", "\\toprule", " & \\multicolumn{3}{c}{success$@5$} & \\multicolumn{3}{c}{success$@20$}\\\\", "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}", "Method & $K{=}2$ & $K{=}3$ & $K{=}n$ & $K{=}2$ & $K{=}3$ & $K{=}n$\\\\", "\\midrule"]
for nm, f in (("Random", "random"), ("Genetic algorithm", GAK), ("Bayesian optimisation", BOK), ("Graph, SFT", "graph_sft"), ("Graph, two-oracle RL", "graph_rl"), ("Qwen3-1.7B, SFT", "qwen_sft"), ("Qwen3-1.7B, two-oracle RL", "qwen_rl")):
    row = []
    for b in (5, 20):
        for K in ("2", "3", "n"):
            e = d["curves"].get(f"40|{f}|{K}|main") or d["curves"].get(f"40|{f[:-1] if f in ('bot','gat') else f}|{K}|main"); row.append("--" if e is None else f"{e['mean'][B.index(b)]:.3f}")
    L.append(nm + " & " + " & ".join(row) + "\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{OUT}/tables/tab_cap.tex", "w").write("\n".join(L) + "\n")



# success by number of sites and by goal type, from data/extra_numbers.md (Markdown rendering of extra.json)
md = open(f"{HERE}/data/extra_numbers.md").read()


def md_table(header):
    i = md.index(header); j = md.index("\n\n", md.index("|---", i))
    rows = [l for l in md[i:j].split("\n") if l.startswith("|")][2:]
    return [[c.strip() for c in r.strip("|").split("|")] for r in rows]


def first(c): return c.split(" ")[0]


tabs = {b: md_table(f"### success@{b}\n| n | tasks") for b in (5, 20, 40)}
L = ["\\begin{tabular}{@{}rr" + "cc" * 3 + "@{}}", "\\toprule", " & & \\multicolumn{2}{c}{success$@5$} & \\multicolumn{2}{c}{success$@20$} & \\multicolumn{2}{c}{success$@40$}\\\\",
     "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}", "sites & tasks & editor & BO & editor & BO & editor & BO\\\\", "\\midrule"]
for k in range(8):
    r = [tabs[5][k][0], tabs[5][k][1]]
    for b in (5, 20, 40):
        r += [first(tabs[b][k][2]), first(tabs[b][k][4])]
    L.append(" & ".join(r) + "\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{OUT}/tables/tab_sites.tex", "w").write("\n".join(L) + "\n")
g = {b: md_table(f"### success@{b} main | robust") for b in (5, 40)}
L = ["\\begin{tabular}{@{}lrcccc@{}}", "\\toprule", "goal & tasks & editor @5 & BO @5 & editor @40 & BO @40\\\\", "\\midrule"]
for k, r5 in enumerate(g[5]):
    r40 = g[40][k]
    if r5[0] == "fix 1": L.append("\\midrule")
    nm = r5[0].replace("Tg", "$T_g$").replace("Egc", "$E_{gc}$").replace("Eea", "$E_{ea}$").replace("fix 1", "1 property to fix").replace("fix 2", "2 properties to fix")
    L.append(" & ".join([nm, r5[1], first(r5[2]), first(r5[3]), first(r40[2]), first(r40[3])]) + "\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{OUT}/tables/tab_goals.tex", "w").write("\n".join(L) + "\n")
print("wrote appendix tables")
