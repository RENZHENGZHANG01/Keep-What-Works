"""Summary of the live runs of one setting (six properties or fused rings; B <= 40): success@B (main oracle) and robust success@B (main AND transported audit TF-B) per arm with
95% parent-clustered bootstrap intervals (500 resamples), paired differences, Claude Sonnet on its 300 tasks next to the other arms on the same tasks.
Arms: editor families (per-task mean over the available seeds) and the search baselines (one run). The JSON is the input of the paper figures.
usage: KWW_SETTING=sixprop|fused KWW_FRAGSET=40 python eval/summarize_shift.py [--out FILE]   (default <live dir>/summary.json)"""
import argparse, os, sys, glob, json, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from live_common import OUT_ROOT, load_lt, task_success
from kww.paths import SETTING
from kww.tasks import MAIN

BG = list(range(1, 41))
trees, scales, lt, aud = load_lt(0)
pos = {j: n for n, (j, _, _) in enumerate(lt)}
N = len(lt)
up, inv = np.unique([i for _, i, _ in lt], return_inverse=True)
GOAL = {j: g for j, _, g in lt}
REQSET = [g.req for _, _, g in lt]
IDX = np.random.default_rng(0).integers(len(up), size=(500, len(up)))


def trace_nq(res_list):
    nm = np.full(N, np.nan); nr = np.full(N, np.nan)
    for r in res_list:
        nm[pos[r["j"]]], nr[pos[r["j"]]] = task_success(r["trace"], GOAL[r["j"]], trees[r["i"]].f0, aud[r["i"]])
    return nm, nr


def curve_tasks(a):
    a = np.asarray(a, float); a = a[None] if a.ndim == 1 else a
    return np.stack([np.mean(a <= b, axis=0) for b in BG])


def pack(x, mask=None, nd=4):
    m = np.ones(N, bool) if mask is None else mask
    xs = np.where(m[None], x, 0.0)
    s = np.stack([np.bincount(inv, weights=xs[k], minlength=len(up)) for k in range(len(x))])
    c = np.bincount(inv, weights=m.astype(float), minlength=len(up))
    est = s[:, IDX].sum(-1) / np.maximum(c[IDX].sum(-1), 1)
    return dict(mean=np.round(s.sum(1) / c.sum(), nd).tolist(), lo=np.round(np.percentile(est, 2.5, axis=1), nd).tolist(), hi=np.round(np.percentile(est, 97.5, axis=1), nd).tolist())


ARMS = {}
FAMS = ("graph_sft", "graph_rl", "qwen_sft", "qwen_rl") if SETTING == "sixprop" else \
       ("graph_sft", "graph_rl", "qwen_sft", "qwen_rl", "graph_dsft", "qwen_dsft", "graph_drl", "qwen_drl")
for fam in FAMS:
    fs = sorted(glob.glob(f"{OUT_ROOT}/editors/{fam}_s?_Kn_latest.pkl"))
    if fs:
        nm, nr = zip(*[trace_nq(pickle.load(open(f, "rb"))["results"]) for f in fs])
        ARMS[fam] = (np.stack(nm), np.stack(nr), len(fs))
for m in ("random", "ga", "bo"):
    f = next((f for f in (f"{OUT_ROOT}/baselines_tuned/{m}_Kn_s0.pkl", f"{OUT_ROOT}/baselines/{m}_Kn_s0.pkl") if os.path.exists(f)), None)
    if f:
        nm, nr = trace_nq(pickle.load(open(f, "rb"))["results"]); ARMS[m] = (nm[None], nr[None], 1)

res = dict(B=BG, n_tasks=N, n_parents=int(len(up)), request_sets=[list(map(int, s)) for s in sorted(set(REQSET))], main=list(MAIN),
           seeds={k: v[2] for k, v in ARMS.items()}, curves={}, paired={}, by_req={}, claude={})
for k, (nm, nr, ns) in ARMS.items():
    for met, w in (("main", nm), ("robust", nr)):
        res["curves"][f"{k}|{met}"] = pack(curve_tasks(w))
for ed in FAMS:
    for bl in ("bo", "ga", "random"):
        if ed in ARMS and bl in ARMS:
            for met, w in (("main", 0), ("robust", 1)):
                res["paired"][f"{ed}-{bl}|{met}"] = pack(curve_tasks(ARMS[ed][w]) - curve_tasks(ARMS[bl][w]))
for a, b in (("qwen_rl", "qwen_sft"), ("graph_rl", "graph_sft")):
    if a in ARMS and b in ARMS:
        for met, w in (("main", 0), ("robust", 1)):
            res["paired"][f"{a}-{b}|{met}"] = pack(curve_tasks(ARMS[a][w]) - curve_tasks(ARMS[b][w]))
for rs in sorted(set(REQSET)):
    m = np.array([s == rs for s in REQSET])
    res["by_req"][str(list(map(int, rs)))] = {k: {"main": [round(float(np.mean(curve_tasks(v[0])[[b - 1 for b in (2, 5, 20, 40)]][:, m])), 3)]} for k, v in ARMS.items()} | {"n": int(m.sum())}
f = f"{OUT_ROOT}/claude/claude_Kn/result.pkl"
if os.path.exists(f):
    d = pickle.load(open(f, "rb"))
    nm, nr = trace_nq(d["results"]); m = ~np.isnan(nm)
    ent = dict(n=int(m.sum()), cost=d["cost"], illegal=sum(r["illegal"] for r in d["results"]) / max(1, sum(r["turns"] for r in d["results"])),
               claude_main=pack(curve_tasks(nm), m), claude_robust=pack(curve_tasks(nr), m), others={})
    for k, (a, b, ns) in ARMS.items():
        ent["others"][f"{k}|main"] = pack(curve_tasks(a), m); ent["others"][f"{k}|robust"] = pack(curve_tasks(b), m)
    res["claude"] = ent
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=f"{OUT_ROOT}/summary.json"); out = ap.parse_args().out
json.dump(res, open(out, "w"))
print("wrote", out, "arms:", {k: v[2] for k, v in ARMS.items()})
