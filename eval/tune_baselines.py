"""Hyper-parameter tuning of the GA / BO baselines for the multi-step setting (K = n_sites, B = 50), on validation tasks only.
Tuning tasks: 300 val parents x 1 goal (seed 5, medium tier). Objective = mean over B in {5,10,20,50} of main-oracle success@B.
usage:  tune_baselines.py run METHOD CFG [--workers 15]    -> <live dir>/tune/{method}_{cfg:02d}.pkl   (one array task per configuration; 8 GA and 12 BO configurations)
        tune_baselines.py select METHOD                    -> writes <live dir>/tuned_hp_{LIB}_{method}.json with the best configuration (copy into configs/baseline_hp_kn_lib*.json)
        tune_baselines.py grid METHOD                      -> prints the configurations"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, json, pickle, time, argparse
import multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import run_baselines_live as rb
from live_common import LIB, OUT_ROOT

BUD_T = (5, 10, 20, 50)
DEFAULT = json.load(open(os.path.join(os.path.dirname(HERE), "configs", f"baseline_hp_k23_lib{LIB}.json")))      # the two-edit tuned values of this library


def grid(method):
    if method == "ga":
        cfgs = [dict(P=P, p_two=0.5, p_cx=0.0, p_mut=m) for P in (3, 6, 12) for m in (0.5, 1.0)]
        cfgs += [dict(P=6, p_two=0.0, p_cx=0.0, p_mut=0.5), dict(P=6, p_two=1.0, p_cx=0.0, p_mut=0.5)]
        return cfgs
    b = dict(DEFAULT["bo_ps"]); other = lambda v, a, c: c if v == a else a
    cfgs = [dict(b)]
    cfgs += [dict(b, noise=0.05), dict(b, l1=4.0), dict(b, l1=16.0), dict(b, l2=other(b["l2"], 16.0, 64.0)), dict(b, sf2=other(b["sf2"], 0.25, 1.0)),
             dict(b, w2=other(b["w2"], 3.0, 10.0)), dict(b, n0=5)]
    cfgs += [dict(b, n0=5, noise=0.05), dict(b, l1=16.0, l2=other(b["l2"], 16.0, 64.0)), dict(b, w2=other(b["w2"], 3.0, 10.0), sf2=other(b["sf2"], 0.25, 1.0)),
             dict(b, l1=4.0, noise=0.05)]
    return cfgs


def tune_tasks():
    from kww.tasks import load_split, sample_goal, get_scales
    trees = load_split("val", "pb", light=True)
    scales, _, _ = get_scales("pb")
    rng = np.random.default_rng(5)
    idx = sorted(int(i) for i in rng.choice(len(trees), 300, replace=False))
    tasks = []
    for j, i in enumerate(idx):
        tr = trees[i]
        g = sample_goal(tr.f0, scales, rng, keep_h=2.0, win=2.0)
        tasks.append((j, i, {k: tr.t[k] for k in ("site_ids", "parent", "root_mapped")}, g, tr.f0))
    return tasks, scales


def tjob(a):
    method, hp, B, j, i, t, g, scales, f0, seed = a
    from kww.live import LiveEnv
    env = LiveEnv(t, None); env.f0 = f0
    rng = np.random.default_rng((seed + 7) * 1_000_003 + j)
    if method == "ga":
        rb.HP_GA = hp; rb.run_ga(env, g, scales, rng, B)
    else:
        rb.run_bo(env, g, scales, rng, B, hp=hp)
    nm = np.inf
    for k, q in enumerate(env.trace, 1):
        if bool(g.ok(np.asarray(q["pb"]))):
            nm = k; break
    return dict(j=j, i=i, n_sites=env.n_sites, nq=env.n_queries, nm=nm)


def summarize(nm):
    nm = np.asarray(nm, float)
    s = {B: float(np.mean(nm <= B)) for B in BUD_T}
    return s, float(np.mean(list(s.values())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["run", "select", "grid"]); ap.add_argument("method", choices=["ga", "bo"]); ap.add_argument("cfg", nargs="?", type=int, default=0)
    ap.add_argument("--workers", type=int, default=15); ap.add_argument("--B", type=int, default=50); ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    G = grid(args.method)
    TD = f"{OUT_ROOT}/tune"
    if args.mode == "grid":
        for k, c in enumerate(G): print(k, c)
        sys.exit(0)
    if args.mode == "select":
        best = None
        for k in range(len(G)):
            f = f"{TD}/{args.method}_{k:02d}.pkl"
            assert os.path.exists(f), f"missing tuning result {f}"
            d = pickle.load(open(f, "rb"))
            if best is None or d["obj"] > best[0]: best = (d["obj"], k, d["hp"])
        out = {"ga": DEFAULT["ga"], "bo_ps": DEFAULT["bo_ps"]}; out["ga" if args.method == "ga" else "bo_ps"] = best[2]
        out["_selected"] = dict(method=args.method, cfg=best[1], val_objective=best[0])
        fn = f"{OUT_ROOT}/tuned_hp_{LIB}_{args.method}.json"
        json.dump(out, open(fn + ".tmp", "w"), indent=1); os.replace(fn + ".tmp", fn)
        print("selected", args.method, "cfg", best[1], "obj", round(best[0], 4), best[2], "->", fn)
        sys.exit(0)
    hp = G[args.cfg]
    os.makedirs(TD, exist_ok=True)
    out_file = f"{TD}/{args.method}_{args.cfg:02d}.pkl"
    if os.path.exists(out_file):
        print("already done", out_file); sys.exit(0)
    tasks, scales = tune_tasks()
    jobs = [(args.method, hp, args.B, j, i, t, g, scales, f0, args.seed) for j, i, t, g, f0 in tasks]
    print(f"{args.method} cfg {args.cfg} {hp}: {len(jobs)} tasks", flush=True)
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=rb._init, maxtasksperchild=200) as pool:
        res = pool.map(tjob, jobs, chunksize=2)
    res.sort(key=lambda r: r["j"])
    s, obj = summarize([r["nm"] for r in res])
    print({B: round(v, 3) for B, v in s.items()}, "objective", round(obj, 4), f"{time.time() - t0:.0f}s", flush=True)
    pickle.dump(dict(method=args.method, cfg=args.cfg, hp=hp, results=res, success=s, obj=obj, lib=LIB), open(out_file + ".tmp", "wb")); os.replace(out_file + ".tmp", out_file)
