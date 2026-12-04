"""Writes tables/numbers.tex (every number quoted in the text as a LaTeX macro) and the LaTeX tables from data/results.json.
Macros: \\V{lib}{arm}{K}{metric}{B} (mean) / \\Vlo / \\Vhi; \\DL{arm}{metric}{B} (+lo/hi): 40 minus 19 fragments (K=n);
\\LG{lib}{arm}{metric}{B}: live (K=n) minus K=2; \\LGK{lib}{arm}{metric}{B}: K=3 minus K=2; \\DI{lib}{arm}{cmp}{metric}{B}: deep increments; \\CL{K}{who}{metric}{B}: Claude / S300 comparison."""
import json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "scripts")); from kwwjson import jpath
OUT = os.environ.get("KWW_PAPER_OUT", os.path.join(HERE, "out"))
d = json.load(open(jpath("results.json")))
B = d["B"]
KEEP = (1, 2, 3, 5, 10, 20, 40)
out = []


def fmt(x, sign=False):
    s = f"{abs(x):.3f}"
    if sign:
        return ("+" if x >= 0 else "$-$") + s
    return ("$-$" if x < 0 else "") + s


def short(k):
    return k.replace("_", "").replace("c2", "cii")


def emit(name, val):
    out.append("\\expandafter\\def\\csname %s\\endcsname{%s}" % (name, val))


for key, c in d["curves"].items():
    lib, fam, K, m = key.split("|")
    for b in KEEP:
        i = B.index(b)
        for suf, arr in (("", c["mean"]), ("lo", c["lo"]), ("hi", c["hi"])):
            emit(f"V{suf}:{lib}:{short(fam)}:{K}:{m}:{b}", fmt(arr[i]))
for key, c in d["diff_lib"].items():
    fam, m = key.split("|")
    for b in KEEP:
        i = B.index(b)
        for suf, arr in (("", c["mean"]), ("lo", c["lo"]), ("hi", c["hi"])):
            emit(f"DL{suf}:{short(fam)}:{m}:{b}", fmt(arr[i], True))
for key, c in d["live_gain"].items():
    p = key.split("|")
    lib, fam = p[0], p[1]; m = p[-1]; kk = "K3" if len(p) == 4 else "n"
    for b in KEEP:
        i = B.index(b)
        for suf, arr in (("", c["mean"]), ("lo", c["lo"]), ("hi", c["hi"])):
            emit(f"LG{kk}{suf}:{lib}:{short(fam)}:{m}:{b}", fmt(arr[i], True))
for lib in ("19", "40"):
    for meth in ("random", "ga", "bo", "gat", "bot"):
        for m in ("main", "robust"):
            a, b2 = d["curves"].get(f"{lib}|{meth}|n|{m}"), d["curves"].get(f"{lib}|{meth}|2|{m}") or d["curves"].get(f"{lib}|{meth[:-1]}|2|{m}")
            if a and b2:
                for b in KEEP:
                    emit(f"LGn:{lib}:{meth}:{m}:{b}", fmt(a["mean"][B.index(b)] - b2["mean"][B.index(b)], True))
for key, c in d["deep_incr"].items():
    lib, fam, cmpn, m = key.split("|")
    for b in KEEP:
        i = B.index(b)
        for suf, arr in (("", c["mean"]), ("lo", c["lo"]), ("hi", c["hi"])):
            emit(f"DI{suf}:{lib}:{short(fam)}:{cmpn}:{m}:{b}", fmt(arr[i], True))
for k, v in d["depth"].items():
    lib, fam = k.split("|")
    for j, nm in enumerate(("d1", "d2", "d3", "d4")):
        emit(f"DEP{nm}:{lib}:{short(fam)}", f"{100 * v['first_success'][j]:.0f}")
    emit(f"DEPge3:{lib}:{short(fam)}", f"{100 * (v['first_success'][2] + v['first_success'][3]):.0f}")
    emit(f"SUCC:{lib}:{short(fam)}", fmt(v["success_rate"]))
for K, e in d["claude"].items():
    bgc = e["B"]
    emit(f"CLcost:{K}", f"{e['cost']:.2f}"); emit(f"CLill:{K}", f"{100 * e['illegal']:.1f}"); emit(f"CLn:{K}", str(e["n"]))
    for b in (1, 2, 3, 5, 10, 20, 40):
        if b not in bgc: continue
        i = bgc.index(b)
        for m in ("main", "robust"):
            emit(f"CL:{K}:claude:{m}:{b}", fmt(e[f"claude_{m}"]["mean"][i]))
            for who in ("graph_sft", "graph_rl", "qwen_sft", "qwen_rl", "graph_dsft", "qwen_dsft", "graph_drl", "qwen_drl", "random", "ga", "bo", "gat", "bot"):
                kk = f"{who}|{m}"
                if kk in e["others"]:
                    emit(f"CL:{K}:{short(who)}:{m}:{b}", fmt(e["others"][kk]["mean"][i]))
BOK = "bot" if "40|bot|n|main" in d["curves"] else "bo"; GAK = "gat" if "40|gat|n|main" in d["curves"] else "ga"
out.append("\\newcommand\\BOKEY{%s}\\newcommand\\GAKEY{%s}" % (BOK, GAK))
for lib in ("19", "40"):
    for who in ("qwendrl", "qwendsft", "graphdsft", "qwensft", "graphsft", "graphdrl", "qwenrl", "graphrl"):
        for b in (2, 5, 10):
            for m in ("main", "robust"):
                num = d["curves"][f"{lib}|{'_'.join([who[:5], who[5:]]) if who.startswith('graph') else '_'.join([who[:4], who[4:]])}|n|{m}"]["mean"][B.index(b)]
                den = d["curves"][f"{lib}|{BOK}|n|{m}"]["mean"][B.index(b)]
                emit(f"RAT:{lib}:{who}:{m}:{b}", f"{num / den:.1f}")
for fam in ("qwen_drl", "graph_drl", "bo", "bot", "ga", "gat", "random"):
    for b in KEEP:
        k = f"40|{fam}|n|"
        if k + "main" in d["curves"]:
            emit(f"Cfm:40:{short(fam)}:{b}", "%.0f" % (100 * d["curves"][k + "robust"]["mean"][B.index(b)] / d["curves"][k + "main"]["mean"][B.index(b)]))
for tag, fn in (("SP", "sixprop40_summary.json"), ("FU", "fused40_summary.json")):
    if not os.path.exists(jpath(fn)): continue
    e6 = json.load(open(jpath(fn)))
    for key, c in e6["curves"].items():
        arm, m = key.split("|")
        for b in (1, 2, 5, 10, 20, 40):
            emit(f"{tag}:{short(arm)}:{m}:{b}", fmt(c["mean"][b - 1]))
    for m in ("main", "robust"):
        c = e6["claude"][f"claude_{m}"]
        for b in (1, 2, 5, 10, 20, 40):
            emit(f"{tag}:claude:{m}:{b}", fmt(c["mean"][b - 1]))
        for key, c in e6["claude"]["others"].items():
            arm, m2 = key.split("|")
            if m2 == m:
                for b in (5, 20, 40): emit(f"{tag}c:{short(arm)}:{m}:{b}", fmt(c["mean"][b - 1]))
    emit(f"{tag}cost", f"{e6['claude']['cost']:.2f}"); emit(f"{tag}ntasks", f"{e6['n_tasks']:,}".replace(",", "{,}"))
emit("NTASKS", f"{d['n_tasks']:,}".replace(",", "{,}")); emit("NPARENTS", f"{d['n_parents']:,}".replace(",", "{,}"))
hdr = "\\makeatletter\n\\newcommand\\V[5]{\\csname V:#1:#2:#3:#4:#5\\endcsname}\n\\newcommand\\Vlo[5]{\\csname Vlo:#1:#2:#3:#4:#5\\endcsname}\n\\newcommand\\Vhi[5]{\\csname Vhi:#1:#2:#3:#4:#5\\endcsname}\n"
hdr += "\\newcommand\\DL[3]{\\csname DL:#1:#2:#3\\endcsname}\n\\newcommand\\DLlo[3]{\\csname DLlo:#1:#2:#3\\endcsname}\n\\newcommand\\DLhi[3]{\\csname DLhi:#1:#2:#3\\endcsname}\n"
hdr += "\\newcommand\\LG[4]{\\csname LGn:#1:#2:#3:#4\\endcsname}\n\\newcommand\\LGlo[4]{\\csname LGnlo:#1:#2:#3:#4\\endcsname}\n\\newcommand\\LGhi[4]{\\csname LGnhi:#1:#2:#3:#4\\endcsname}\n\\newcommand\\LGK[4]{\\csname LGK3:#1:#2:#3:#4\\endcsname}\n"
hdr += "\\newcommand\\DI[5]{\\csname DI:#1:#2:#3:#4:#5\\endcsname}\n\\newcommand\\DIlo[5]{\\csname DIlo:#1:#2:#3:#4:#5\\endcsname}\n\\newcommand\\DIhi[5]{\\csname DIhi:#1:#2:#3:#4:#5\\endcsname}\n"
hdr += "\\newcommand\\DEP[3]{\\csname DEP#1:#2:#3\\endcsname}\n\\newcommand\\SUCC[2]{\\csname SUCC:#1:#2\\endcsname}\n\\newcommand\\CL[4]{\\csname CL:#1:#2:#3:#4\\endcsname}\n\\newcommand\\CLinfo[2]{\\csname CL#1:#2\\endcsname}\n\\newcommand\\Cfm[3]{\\csname Cfm:#1:#2:#3\\endcsname}\n\\newcommand\\XP[4]{\\csname #1:#2:#3:#4\\endcsname}\n\\newcommand\\XI[1]{\\csname #1\\endcsname}\n\\newcommand\\RAT[4]{\\csname RAT:#1:#2:#3:#4\\endcsname}\n\\makeatother\n"
open(f"{OUT}/tables/numbers.tex", "w").write(hdr + "\n".join(out) + "\n")


def g(lib, fam, K, m, b):
    c = d["curves"].get(f"{lib}|{fam}|{K}|{m}")
    return None if c is None else c["mean"][B.index(b)]


def cell(x, best=None):
    if x is None: return "--"
    s = f"{x:.3f}"
    return f"\\textbf{{{s}}}" if best is not None and abs(x - best) < 5e-4 else s


# Table 1: main results, 40 fragments, K = n_sites
BS = (2, 5, 20, 40)
rows = [("Random", "random"), ("Genetic algorithm", "ga"), ("Bayesian optimisation", "bo"), None,
        ("Graph editor, SFT", "graph_sft"), ("\\quad+ long-chain training", "graph_dsft"), ("\\quad+ two-oracle RL", "graph_drl"), None,
        ("Qwen3-1.7B editor, SFT", "qwen_sft"), ("\\quad+ long-chain training", "qwen_dsft"), ("\\quad+ two-oracle RL", "qwen_drl")]
if any(k.startswith("40|bot|") for k in d["curves"]):
    rows[1] = ("Genetic algorithm", "gat"); rows[2] = ("Bayesian optimisation", "bot")
bestm = {b: max(g("40", f, "n", "main", b) for _, f in [r for r in rows if r]) for b in BS}
bestr = {b: max(g("40", f, "n", "robust", b) for _, f in [r for r in rows if r]) for b in BS}
L = ["\\begin{tabular}{@{}l" + "c" * 4 + "c" * 4 + "@{}}", "\\toprule",
     " & \\multicolumn{4}{c}{success$@B$ (main oracle)} & \\multicolumn{4}{c}{success$@B$ (robust)}\\\\",
     "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}", "Method & " + " & ".join(f"{b}" for b in BS) + " & " + " & ".join(f"{b}" for b in BS) + "\\\\", "\\midrule"]
for r in rows:
    if r is None:
        L.append("\\midrule"); continue
    nm, f = r
    L.append(nm + " & " + " & ".join(cell(g("40", f, "n", "main", b), bestm[b]) for b in BS) + " & " + " & ".join(cell(g("40", f, "n", "robust", b), bestr[b]) for b in BS) + "\\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(f"{OUT}/tables/tab_main.tex", "w").write("\n".join(L) + "\n")
print("wrote tables/numbers.tex and tab_main.tex", len(out), "macros")
