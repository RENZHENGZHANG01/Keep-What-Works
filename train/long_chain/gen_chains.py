"""Expert-iteration data generation: live rollouts of the current editor on TRAIN parents; the first successful chain of every task is kept as supervised examples.
usage: gen_chains.py FAMILY(graph|qwen) SEED ROUND [--shard i --nshards n] [--n_tasks 24000] [--B 30] [--ckpt PATH]
Round 1 uses the supervised checkpoint; round r>1 uses deep/ei/{family}_s{seed}_r{r-1}.pt."""
import argparse, os, sys, time, pickle
import multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from engine import *

ap = argparse.ArgumentParser()
ap.add_argument("family"); ap.add_argument("seed", type=int); ap.add_argument("round", type=int)
ap.add_argument("--shard", type=int, default=0); ap.add_argument("--nshards", type=int, default=1)
ap.add_argument("--n_tasks", type=int, default=24000); ap.add_argument("--B", type=int, default=30); ap.add_argument("--chunk", type=int, default=128)
ap.add_argument("--ckpt", default=""); ap.add_argument("--workers", type=int, default=14)
ap.add_argument("--iter_max", type=int, default=300); ap.add_argument("--min_sites", type=int, default=3); ap.add_argument("--device", default="cuda")
args = ap.parse_args()
os.makedirs(f"{DEEP_ROOT}/ei", exist_ok=True)
out_file = f"{DEEP_ROOT}/ei/chains_{args.family}_s{args.seed}_r{args.round}_sh{args.shard}of{args.nshards}.pkl"
if os.path.exists(out_file):
    print("already done", out_file); sys.exit(0)
pool = mp.Pool(args.workers)                      # fork before CUDA

import torch
from kww.tasks import load_split, sample_goal, get_scales
from kww.live import LiveEnv, OracleCPU
from kww.paths import ORACLE_TFA

ckpt = args.ckpt or (INIT[args.family][args.seed] if args.round == 1 else f"{DEEP_ROOT}/ei/{args.family}_s{args.seed}_r{args.round - 1}.pt")
net, ck, is_text, deep = load_net(ckpt, args.device)
scales, mu, sd = get_scales("pb")
ctx = dict(is_text=is_text, deep=deep, scales=scales, mu=mu, sd=sd, device=args.device)
print(f"gen {args.family} s{args.seed} r{args.round} shard {args.shard}/{args.nshards} ckpt {ckpt} deep={deep}", flush=True)
trees = load_split("train", "pb", pattern="0*", light=True)
pool_idx = [i for i, tr in enumerate(trees) if len(tr.t["site_ids"]) >= args.min_sites]
print(f"train parents {len(trees)}, with >= {args.min_sites} sites {len(pool_idx)}", flush=True)
trng = np.random.default_rng((args.seed * 100 + args.round) * 7919 + 13)
task_parent = trng.choice(pool_idx, args.n_tasks, replace=True)
mine = list(range(args.shard, args.n_tasks, args.nshards))
scorer = OracleCPU(args.device, partner=ORACLE_TFA)      # TF-A partner (training); TF-B stays held out


class Run(Item):
    __slots__ = ("j", "i", "par", "nroll", "iters", "done", "succ", "succ_node")

    def __init__(self, j):
        i = int(task_parent[j]); tr = trees[i]
        rng = np.random.default_rng(((args.seed * 100 + args.round) * 10 ** 6 + j) * 3 + 1)
        goal = sample_goal(tr.f0, scales, rng, keep_h=float(rng.choice([1.0, 2.0, 3.0])), win=float(rng.choice([1.0, 2.0, 3.0])))
        super().__init__(LiveEnv(tr.t, None), goal, tr.f0, None, rng)
        self.j, self.i, self.par, self.nroll, self.iters, self.done, self.succ, self.succ_node = j, i, {}, 0, 0, False, False, None
        self.cur = None


def extract(r):
    """chain steps from the root to r.succ_node via parent pointers -> list of supervised examples (+ final STOP)."""
    path = []; n = r.succ_node
    while n != r.env.root:
        p, a = r.par[n]; path.append((p, a, n)); n = p
    path.reverse()
    steps = []
    t = Item(r.env, r.goal, r.f0, None, None)
    for p, a, c in path:
        t.cur = r.env.nodes[p]
        st, gf, m, allow = featurize(t, ctx)
        steps.append(dict(st=st, gf=gf, unused=np.array([sid not in t.cur.used for sid in r.env.site_ids] + [False] * (8 - len(r.env.site_ids))), act=int(a), depth=t.cur.depth))
    from kww.policy import STOP
    t.cur = r.env.nodes[r.succ_node]
    st, gf, m, allow = featurize(t, ctx)
    steps.append(dict(st=st, gf=gf, unused=np.array([sid not in t.cur.used for sid in r.env.site_ids] + [False] * (8 - len(r.env.site_ids))), act=int(STOP), depth=t.cur.depth))
    return steps


@torch.no_grad()
def run_chunk(runs):
    while True:
        act = [r for r in runs if not r.done]
        if not act:
            break
        for r in act:
            if r.cur is None:
                r.cur = r.env.root_node; r.nroll += 1; r.greedy = r.nroll == 1
        res, _ = sample_step(act, pool, net, ctx)
        pairs = []
        for r, (kind, a, n) in zip(act, res):
            if kind == "node" and n.psmiles not in r.env.vals and n.psmiles != r.env.root and r.env.n_queries < args.B:
                r.par.setdefault(n.psmiles, (r.cur.psmiles, a))
            pairs.append((r, n))
        score_nodes(pairs, scorer, args.B)
        for r, (kind, a, n) in zip(act, res):
            r.iters += 1
            if kind == "node" and n.psmiles in r.env.vals and not r.succ and bool(r.goal.ok(r.env.vals[n.psmiles][0])) and n.psmiles in r.par:
                r.succ, r.succ_node, r.done = True, n.psmiles, True; continue
            if r.env.n_queries >= args.B or r.iters >= args.iter_max:
                r.done = True; continue
            if kind != "node":
                r.cur = None
            else:
                r.cur = n if r.env.can_extend(n) else None


chains, stats = [], []; t0 = time.time()
for c0 in range(0, len(mine), args.chunk):
    runs = [Run(j) for j in mine[c0:c0 + args.chunk]]
    run_chunk(runs)
    for r in runs:
        d = r.env.nodes[r.succ_node].depth if r.succ else -1
        stats.append(dict(j=r.j, i=r.i, n_sites=r.env.n_sites, succ=r.succ, nq=r.env.n_queries, depth=d))
        if r.succ:
            chains.append(dict(j=r.j, i=r.i, steps=extract(r)))
    sc = np.mean([s["succ"] for s in stats]); dd = np.array([s["depth"] for s in stats if s["succ"]])
    print(f"chunk {c0 // args.chunk + 1}/{(len(mine) + args.chunk - 1) // args.chunk}: {time.time() - t0:.0f}s tasks {len(stats)} success {sc:.3f} depth hist(1,2,3,4+) {[float((dd == k).mean()) for k in (1, 2, 3)] + [float((dd >= 4).mean())] if len(dd) else None} mean nq {np.mean([s['nq'] for s in stats]):.1f}", flush=True)
pickle.dump(dict(args=vars(args), ckpt=ckpt, chains=chains, stats=stats), open(out_file + ".tmp", "wb")); os.replace(out_file + ".tmp", out_file)
print("saved", out_file, len(chains), "chains", flush=True)
