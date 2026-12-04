"""Aggregates every number the paper uses from the raw live-run traces (4,000 frozen tasks, 3 seeds) into results/json/results.json.
Run: KWW_DATA_ROOT=<data root> python figures/scripts/aggregate.py
success@B = share of tasks whose first success (all requested properties in range under the main oracle; robust = also under the held-out audit oracle) is found within B distinct queried structures;
per-task success is the mean over the seeds of a family; 95% CIs are percentile bootstraps over parents (1,000 parents)."""
import os, sys, glob, json, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kwwenv
from live_common import load_lt, task_success
R = kwwenv.ROOT
ROOT = {"19": f"{R}/lib19/live", "40": f"{R}/lib40/live"}
from kwwjson import jpath
OUT = jpath("results.json")
BG = list(range(1, 51))
trees, scales, lt, aud = load_lt(0)
pos = {j: n for n, (j, _, _) in enumerate(lt)}
N = len(lt)
PAR = np.array([i for _, i, _ in lt]); up, inv = np.unique(PAR, return_inverse=True)
NS = np.array([len(trees[i].t["site_ids"]) for _, i, _ in lt])
GOAL = {j: g for j, _, g in lt}
rng = np.random.default_rng(0)
IDX = rng.integers(len(up), size=(500, len(up)))
CNT = np.bincount(inv, minlength=len(up)).astype(float)


def trace_nq(res_list):
    nm = np.full(N, np.nan); nr = np.full(N, np.nan)
    for r in res_list:
        p = pos[r["j"]]; i = r["i"]
        nm[p], nr[p] = task_success(r["trace"], GOAL[r["j"]], trees[i].f0, aud[i])
    return nm, nr


def curve_tasks(a, bg=BG):
    """a: (n_seeds, N) first-success counts -> (len(bg), N) per-task success probability."""
    a = np.asarray(a, float); a = a[None] if a.ndim == 1 else a
    return np.stack([np.mean(a <= b, axis=0) for b in bg])


def boot(x, mask=None):
    """x: (nb, N) per-task values -> mean, lo, hi (nb,) with parent-clustered bootstrap."""
    m = np.ones(N, bool) if mask is None else mask
    xs = np.where(m[None], x, 0.0)
    s = np.stack([np.bincount(inv, weights=xs[k], minlength=len(up)) for k in range(len(x))])
    c = np.bincount(inv, weights=m.astype(float), minlength=len(up))
    est = s[:, IDX].sum(-1) / np.maximum(c[IDX].sum(-1), 1)
    mean = s.sum(1) / c.sum()
    return mean.tolist(), np.percentile(est, 2.5, axis=1).tolist(), np.percentile(est, 97.5, axis=1).tolist()


def pack(x, mask=None, nd=4):
    m, lo, hi = boot(x, mask)
    return dict(mean=np.round(m, nd).tolist(), lo=np.round(lo, nd).tolist(), hi=np.round(hi, nd).tolist())


def load_editor(lib, fam, K, branch="latest"):
    fs = sorted(glob.glob(f"{ROOT[lib]}/editors/{fam}_s?_K{K}_{branch}.pkl"))
    if not fs: return None
    nm, nr = zip(*[trace_nq(pickle.load(open(f, "rb"))["results"]) for f in fs])
    return np.stack(nm), np.stack(nr)


def load_base(lib, meth, K, sub="baselines"):
    f = f"{ROOT[lib]}/{sub}/{meth}_K{K}_s0.pkl"
    if not os.path.exists(f): return None
    nm, nr = trace_nq(pickle.load(open(f, "rb"))["results"])
    return nm[None], nr[None]


FAM = ["graph_sft", "graph_rl", "qwen_sft", "qwen_rl", "graph_dsft", "graph_drl", "qwen_dsft", "qwen_drl", "graph_c2", "qwen_c2"]
res = dict(B=BG, n_tasks=N, n_parents=int(len(up)), curves={}, diff_lib={}, live_gain={}, deep_incr={}, depth={}, claude={}, notes={})
cache = {}
for lib in ("19", "40"):
    for fam in FAM:
        for K in ("2", "3", "n"):
            e = load_editor(lib, fam, K)
            if e is None: continue
            cache[(lib, fam, K)] = e
            for k, w in (("main", 0), ("robust", 1)):
                res["curves"][f"{lib}|{fam}|{K}|{k}"] = pack(curve_tasks(e[w]))
    for meth in ("random", "ga", "bo"):
        for K in ("2", "3", "n"):
            for sub, tag in (("baselines", ""), ("baselines_tuned", "t")):
                b = load_base(lib, meth, K, sub)
                if b is None: continue
                cache[(lib, meth + tag, K)] = b
                for k, w in (("main", 0), ("robust", 1)):
                    res["curves"][f"{lib}|{meth}{tag}|{K}|{k}"] = pack(curve_tasks(b[w]))
    print(lib, "loaded", flush=True)


def paired(a, b, w, mask=None):
    return pack(curve_tasks(a[w]) - curve_tasks(b[w]), mask)


for fam in FAM:
    for k, w in (("main", 0), ("robust", 1)):
        if ("19", fam, "n") in cache and ("40", fam, "n") in cache:
            res["diff_lib"][f"{fam}|{k}"] = paired(cache[("40", fam, "n")], cache[("19", fam, "n")], w)
for meth in ("random", "ga", "bo", "gat", "bot"):
    for k, w in (("main", 0), ("robust", 1)):
        if ("19", meth, "n") in cache and ("40", meth, "n") in cache:
            res["diff_lib"][f"{meth}|{k}"] = paired(cache[("40", meth, "n")], cache[("19", meth, "n")], w)
for lib in ("19", "40"):
    for fam in FAM:
        if (lib, fam, "n") in cache and (lib, fam, "2") in cache:
            for k, w in (("main", 0), ("robust", 1)):
                res["live_gain"][f"{lib}|{fam}|{k}"] = paired(cache[(lib, fam, "n")], cache[(lib, fam, "2")], w)
                if (lib, fam, "3") in cache:
                    res["live_gain"][f"{lib}|{fam}|K3|{k}"] = paired(cache[(lib, fam, "3")], cache[(lib, fam, "2")], w)
    for d, z, nm_ in (("graph_dsft", "graph_sft", "dsft-z"), ("graph_dsft", "graph_c2", "dsft-c2"), ("graph_drl", "graph_rl", "drl-zrl"),
                      ("qwen_dsft", "qwen_sft", "dsft-z"), ("qwen_dsft", "qwen_c2", "dsft-c2"), ("qwen_drl", "qwen_rl", "drl-zrl"),
                      ("graph_rl", "graph_sft", "rl-sft"), ("qwen_rl", "qwen_sft", "rl-sft"), ("graph_drl", "graph_dsft", "drl-dsft"), ("qwen_drl", "qwen_dsft", "drl-dsft")):
        if (lib, d, "n") in cache and (lib, z, "n") in cache:
            for k, w in (("main", 0), ("robust", 1)):
                res["deep_incr"][f"{lib}|{d}|{nm_}|{k}"] = paired(cache[(lib, d, "n")], cache[(lib, z, "n")], w)
# depth of the first (main) success and of queried nodes, K=n, all seeds pooled
for lib in ("19", "40"):
    for fam in FAM:
        fs = sorted(glob.glob(f"{ROOT[lib]}/editors/{fam}_s?_Kn_latest.pkl"))
        if not fs: continue
        ds = np.zeros(4); dq = np.zeros(4); nsucc = 0; ntask = 0
        for f in fs:
            for r in pickle.load(open(f, "rb"))["results"]:
                ntask += 1
                for q in r["trace"][:40]:
                    dq[min(len(q["edits"]), 4) - 1] += 1
                for q in r["trace"][:40]:
                    if GOAL[r["j"]].ok(np.asarray(q["pb"])):
                        ds[min(len(q["edits"]), 4) - 1] += 1; nsucc += 1; break
        res["depth"][f"{lib}|{fam}"] = dict(first_success=(ds / max(ds.sum(), 1)).round(4).tolist(), queried=(dq / dq.sum()).round(4).tolist(), success_rate=round(nsucc / ntask, 4))
# Claude on S300 vs editors / baselines on the same tasks
for K in ("2", "n"):
    f = f"{ROOT['40']}/claude/claude_K{K}/result.pkl"
    if not os.path.exists(f): continue
    d = pickle.load(open(f, "rb")); cost = d["cost"]; bg = list(range(1, 21))
    f40 = f"{ROOT['40']}/claude_b40/claude/claude_Kn/result.pkl"
    if K == "n" and os.path.exists(f40):
        d40 = pickle.load(open(f40, "rb")); cost += d40["cost"]; bg = list(range(1, 41)); dd = d40
    else:
        dd = d
    nm, nr = trace_nq(dd["results"]); m = ~np.isnan(nm)
    entry = dict(n=int(m.sum()), cost=cost, illegal=sum(r["illegal"] for r in (d["results"] + (dd["results"] if dd is not d else []))) / max(1, sum(r["turns"] for r in (d["results"] + (dd["results"] if dd is not d else [])))),
                 B=bg, claude_main=pack(curve_tasks(nm, bg), m), claude_robust=pack(curve_tasks(nr, bg), m), others={})
    for name in ("graph_sft", "graph_rl", "qwen_sft", "qwen_rl", "graph_dsft", "qwen_dsft", "graph_drl", "qwen_drl"):
        if ("40", name, K) in cache:
            for k, w in (("main", 0), ("robust", 1)):
                entry["others"][f"{name}|{k}"] = pack(curve_tasks(cache[("40", name, K)][w], bg), m)
    for meth in ("random", "ga", "bo", "gat", "bot"):
        if ("40", meth, K) in cache:
            for k, w in (("main", 0), ("robust", 1)):
                entry["others"][f"{meth}|{k}"] = pack(curve_tasks(cache[("40", meth, K)][w], bg), m)
    res["claude"][K] = entry
res["notes"]["n_sites_dist"] = np.bincount(NS).tolist()
json.dump(res, open(OUT, "w"))
print("wrote", OUT, len(res["curves"]), "curves")
