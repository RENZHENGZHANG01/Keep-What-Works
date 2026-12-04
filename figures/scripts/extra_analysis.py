"""Extra breakdowns of the main-line live traces (40 fragments, K=n, 4,000 tasks, budgets <= 40) -> results/json/extra.json.
Run: KWW_DATA_ROOT=<data root> python figures/scripts/extra_analysis.py
Protocol identical to aggregate.py: per-task success = mean over seeds, 95% intervals = parent-clustered bootstrap (500 resamples)."""
import os, sys, glob, json, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kwwenv
from live_common import load_lt, task_success
R = kwwenv.ROOT
ROOT = R + "/lib40/live"
from kwwjson import jpath
OUT = jpath("extra.json")
BG = list(range(1, 41))
trees, scales, lt, aud = load_lt(0)
pos = {j: n for n, (j, _, _) in enumerate(lt)}
N = len(lt)
PAR = np.array([i for _, i, _ in lt]); up, inv = np.unique(PAR, return_inverse=True)
NS = np.array([len(trees[i].t["site_ids"]) for _, i, _ in lt])
GOAL = {j: g for j, _, g in lt}
REQ = np.array([GOAL[j].req for j, _, _ in lt], dtype=object)
REQS = [tuple(g.req) for _, _, g in lt]
NFIX = np.array([len(GOAL[j].fix) for j, _, _ in lt])
rng = np.random.default_rng(0)
IDX = rng.integers(len(up), size=(500, len(up)))


def trace_nq(res_list):
    nm = np.full(N, np.nan); nr = np.full(N, np.nan)
    for r in res_list:
        p = pos[r["j"]]; i = r["i"]
        nm[p], nr[p] = task_success(r["trace"], GOAL[r["j"]], trees[i].f0, aud[i])
    return nm, nr


def curve_tasks(a, bg=BG):
    a = np.asarray(a, float); a = a[None] if a.ndim == 1 else a
    return np.stack([np.mean(a <= b, axis=0) for b in bg])


def est(x, mask=None):
    m = np.ones(N, bool) if mask is None else mask
    xs = np.where(m[None], x, 0.0)
    s = np.stack([np.bincount(inv, weights=xs[k], minlength=len(up)) for k in range(len(x))])
    c = np.bincount(inv, weights=m.astype(float), minlength=len(up))
    e = s[:, IDX].sum(-1) / np.maximum(c[IDX].sum(-1), 1)
    return s.sum(1) / c.sum(), e


def pack(x, mask=None, nd=4):
    mean, e = est(x, mask)
    return dict(mean=np.round(mean, nd).tolist(), lo=np.round(np.percentile(e, 2.5, axis=1), nd).tolist(), hi=np.round(np.percentile(e, 97.5, axis=1), nd).tolist())


def load_files(fs):
    nm, nr = zip(*[trace_nq(pickle.load(open(f, "rb"))["results"]) for f in fs])
    return np.stack(nm), np.stack(nr)


def editors(fam):
    return load_files(sorted(glob.glob(f"{ROOT}/editors/{fam}_s?_Kn_latest.pkl")))


def base(meth, sub):
    nm, nr = trace_nq(pickle.load(open(f"{ROOT}/{sub}/{meth}_Kn_s0.pkl", "rb"))["results"])
    return nm[None], nr[None]


ARMS = {"qwen_drl": editors("qwen_drl"), "graph_drl": editors("graph_drl"),
        "bot": base("bo", "baselines_tuned"), "gat": base("ga", "baselines_tuned"), "random": base("random", "baselines")}
print("loaded", flush=True)
CUR = {(a, w): curve_tasks(v[w]) for a, v in ARMS.items() for w in (0, 1)}
res = dict(B=BG, overall={}, by_sites={}, by_goal={}, by_fix={}, queries={}, ei={}, n_tasks=N)
for (a, w), c in CUR.items():
    res["overall"][f"{a}|{'main' if w == 0 else 'robust'}"] = pack(c)
for n in range(1, 9):
    mk = NS == n
    res["by_sites"][str(n)] = dict(n_tasks=int(mk.sum()), n_parents=int(len(np.unique(PAR[mk]))))
    for (a, w), c in CUR.items():
        sub = c[[4, 19, 39]]
        res["by_sites"][str(n)][f"{a}|{'main' if w == 0 else 'robust'}"] = {str(b): pack(sub[k:k + 1], mk) for k, b in zip(range(3), (5, 20, 40))}
sets = sorted(set(REQS))
for s in sets:
    mk = np.array([r == s for r in REQS])
    key = "+".join(["Tg", "Egc", "Eea"][i] for i in s)
    res["by_goal"][key] = dict(n_tasks=int(mk.sum()))
    for (a, w), c in CUR.items():
        res["by_goal"][key][f"{a}|{'main' if w == 0 else 'robust'}"] = {str(b): pack(c[[b - 1]], mk) for b in (5, 20, 40)}
for f in sorted(set(NFIX.tolist())):
    mk = NFIX == f
    res["by_fix"][str(f)] = dict(n_tasks=int(mk.sum()))
    for (a, w), c in CUR.items():
        res["by_fix"][str(f)][f"{a}|{'main' if w == 0 else 'robust'}"] = {str(b): pack(c[[b - 1]], mk) for b in (5, 20, 40)}
# queries needed to reach a success level (overall mean curve; interval from the bootstrap curves)
for a in ARMS:
    mean, e = est(CUR[(a, 0)])
    out = {}
    for thr in (0.25, 0.5, 0.7):
        def first(c):
            ok = np.where(c >= thr)[0]
            return int(ok[0] + 1) if len(ok) else None
        fb = [first(e[:, k]) for k in range(e.shape[1])]
        fb_num = np.array([41 if v is None else v for v in fb])
        out[str(thr)] = dict(B=first(mean), lo=int(np.percentile(fb_num, 2.5)), hi=int(np.percentile(fb_num, 97.5)))
    res["queries"][a] = out
# expert iteration ladder (seed 0): SFT -> round 1 -> round 2 -> round 3 (= long-chain SFT)
rounds = {"0": "qwen_sft_s0", "1": "qwen_dsft_r1_s0", "2": "qwen_dsft_r2_s0", "3": "qwen_dsft_s0"}
rounds_g = {"0": "graph_sft_s0", "1": "graph_dsft_r1_s0", "2": "graph_dsft_r2_s0", "3": "graph_dsft_s0"}
for fam, rr in (("qwen", rounds), ("graph", rounds_g)):
    res["ei"][fam] = {}
    for r, nmf in rr.items():
        nm, nr = load_files([f"{ROOT}/editors/{nmf}_Kn_latest.pkl"])
        res["ei"][fam][r] = {f"{m}|{b}": pack(curve_tasks(v, [b])) for m, v in (("main", nm), ("robust", nr)) for b in (5, 20, 40)}
        print("ei", fam, r, flush=True)
json.dump(res, open(OUT, "w"))
print("wrote", OUT)
