"""Live evaluation of a trained editor: it walks edit chains of up to K edits on the live environment, the oracle (PB3 main + TF-B audit) scores every new structure (1 query),
the editor sees the values and continues or stops; a chain ends at STOP / no legal action / K edits / a structure that cannot be extended; the next rollout restarts from the parent
(rollout 0 greedy, the others sampled at temperature 1). A query is a distinct non-parent structure. Tasks run to B_max queries (no early stop at success: the editor never sees a
success flag) so main and robust success come from the same trace.
usage: run_editor_live.py FAMILY SEED K(2|3|n) [--B 50] [--limit N] [--chunk 128] [--out DIR]     -> <live dir>/editors/FAMILY_sSEED_KK_latest.pkl"""
import argparse, os, sys, time, pickle
import multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from live_common import FAMILIES, OUT_ROOT, load_lt, task_success
from kww.live import LiveEnv, edit_job, N_FRAG

ap = argparse.ArgumentParser()
ap.add_argument("family"); ap.add_argument("seed", type=int); ap.add_argument("K")
ap.add_argument("--B", type=int, default=50); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--chunk", type=int, default=128)
ap.add_argument("--out", default=OUT_ROOT); ap.add_argument("--workers", type=int, default=14); ap.add_argument("--iter_max", type=int, default=400)
ap.add_argument("--cand_block", type=int, default=4); ap.add_argument("--device", default="cuda")
args = ap.parse_args()
K = None if args.K == "n" else int(args.K)
tag = f"{args.family}_s{args.seed}_K{args.K}_latest"
os.makedirs(f"{args.out}/editors", exist_ok=True)
out_file = f"{args.out}/editors/{tag}.pkl"
if os.path.exists(out_file):
    print("already done", out_file); sys.exit(0)
pool = mp.Pool(args.workers)       # fork before CUDA is initialised

import torch
from kww.policy import Policy, goal_feats, state_arrays, MAX_SITES, N_ACT, STOP
from kww.evalpol import _forward
from kww.tasks import get_scales
from kww.live import OracleCPU

trees, scales, lt, aud = load_lt(args.limit)
_, mu, sd = get_scales("pb")
print(f"{tag}: {len(lt)} tasks, B_max {args.B}", flush=True)
ck = torch.load(FAMILIES[args.family][args.seed], map_location="cpu", weights_only=False)
assert np.allclose(ck["scales"], scales) and bool(ck["feedback"])
is_text = ck.get("kind") == "qwen"
deep = bool(ck.get("deep"))      # long-chain editors get the chain-depth input
if is_text:
    from kww.qwenpolicy import QwenPolicy, tagged_smiles
    net = QwenPolicy(ck["path"], ck["lora_r"], ck["lora_alpha"], dev=args.device, grad_ckpt=False)
    net.load_trainable(ck["trainable"])
else:
    net = Policy(ck["d"], ck["layers"]).to(args.device); net.load_state_dict(ck["state"])
net.eval()
scorer = OracleCPU(args.device)


class Run:
    def __init__(self, j, i, g):
        self.j, self.i, self.g = j, i, g
        self.tr = trees[i]; self.env = LiveEnv(self.tr.t, K)
        self.rng = np.random.default_rng((args.seed + 1) * 1_000_003 + j)
        self.f0 = self.tr.f0; self.cur = None; self.nroll = 0; self.greedy = False; self.iters = 0; self.done = False

    def vals(self, node):
        return self.f0 if node.psmiles == self.env.root else self.env.vals[node.psmiles][0]


def encode(r, node):
    if is_text:
        return tagged_smiles(node.mapped, r.env.site_ids, node.used)
    return state_arrays(node.mapped, r.env.site_ids, node.used)


@torch.no_grad()
def run_chunk(runs):
    t0 = time.time()
    while True:
        act = [r for r in runs if not r.done]
        if not act:
            break
        for r in act:
            if r.cur is None:
                r.cur = r.env.root_node; r.nroll += 1; r.greedy = r.nroll == 1
        sts, gfs, masks, stops = [], [], [], []
        for r in act:
            n = r.cur
            sts.append(encode(r, n)); gfs.append(goal_feats(r.g, r.f0, r.vals(n), scales, mu, sd, min(n.depth, 1), True, depth=n.depth if deep else 0))
            m = np.zeros((MAX_SITES, N_FRAG), bool)
            for si, sid in enumerate(r.env.site_ids):
                if sid not in n.used:
                    m[si, :] = True
            masks.append(m); stops.append(n.depth >= 1)
        probs = np.zeros((len(act), N_ACT), np.float32)
        for c0 in range(0, len(act), 256):
            probs[c0:c0 + 256] = _forward(net, sts[c0:c0 + 256], gfs[c0:c0 + 256], masks[c0:c0 + 256], stops[c0:c0 + 256], args.device, 1.0).exp().cpu().numpy()
        orders = []
        for r, p in zip(act, probs):
            legal = p > 0
            if r.greedy:
                o = np.argsort(-p, kind="stable")
            else:
                key = np.where(legal, np.log(np.maximum(p, 1e-30)) + r.rng.gumbel(size=N_ACT), -np.inf)
                o = np.argsort(-key, kind="stable")
            orders.append(o[: int(legal.sum())])
        res = [None] * len(act); pos = [0] * len(act); pend = list(range(len(act)))
        while pend:
            jobs, who = [], []
            for i in pend:
                for a in orders[i][pos[i]: pos[i] + args.cand_block]:
                    a = int(a)
                    if a == STOP:
                        who.append((i, a, -1, -1)); jobs.append(None)
                    else:
                        si, fi = divmod(a, N_FRAG); who.append((i, a, si, fi)); jobs.append(act[i].env.job(act[i].cur, si, fi))
            real = [j for j in jobs if j is not None]
            outs = iter(pool.map(edit_job, real, chunksize=8)) if real else iter(())
            got = {}
            for (i, a, si, fi), jb in zip(who, jobs):
                o = None if jb is None else next(outs)
                got.setdefault(i, []).append((a, si, fi, o))
            npend = []
            for i in pend:
                done_i = False
                for a, si, fi, o in got.get(i, []):
                    if a == STOP:
                        res[i] = ("stop", None); done_i = True; break
                    if o is not None:
                        res[i] = ("node", act[i].env.ingest(act[i].cur, si, fi, o)); done_i = True; break
                if not done_i:
                    pos[i] += args.cand_block
                    if pos[i] >= len(orders[i]):
                        res[i] = ("stop", None)
                    else:
                        npend.append(i)
            pend = npend
        # score new nodes
        new, who = [], []
        for r, (kind, n) in zip(act, res):
            if kind == "node" and n.psmiles not in r.env.vals and r.env.n_queries < args.B:
                new.append(n.psmiles); who.append((r, n))
        if new:
            sc = scorer.score(new)
            for (r, n), (pb, tb) in zip(who, sc):
                r.env.record(n, pb, tb)
        for r, (kind, n) in zip(act, res):
            r.iters += 1
            if r.env.n_queries >= args.B or r.iters >= args.iter_max:
                r.done = True; continue
            if kind == "stop":
                r.cur = None; continue
            r.cur = n if r.env.can_extend(n) else None
    return time.time() - t0


results = []; part_file = out_file + ".part"
if os.path.exists(part_file):
    results = pickle.load(open(part_file, "rb"))        # resume after a time-out / preemption
    print("resuming with", len(results), "tasks done", flush=True)
for c0 in range(len(results), len(lt), args.chunk):
    chunk = lt[c0:c0 + args.chunk]
    runs = [Run(j, i, g) for j, i, g in chunk]
    secs = run_chunk(runs)
    for r in runs:
        results.append(dict(j=r.j, i=r.i, n_sites=r.env.n_sites, iters=r.iters, nroll=r.nroll, nq=r.env.n_queries,
                            trace=[dict(edits=q["edits"], pb=q["pb"], tfb=q["tfb"], node=q["node"]) for q in r.env.trace]))
    nm = [task_success(x["trace"], g, trees[i].f0, aud[i])[0] for x, (j, i, g) in zip(results[-len(chunk):], chunk)]
    pickle.dump(results, open(part_file + ".tmp", "wb")); os.replace(part_file + ".tmp", part_file)
    print(f"chunk {c0 // args.chunk + 1}/{(len(lt) + args.chunk - 1) // args.chunk}: {secs:.0f}s; success@2 {np.mean(np.array(nm) <= 2):.3f} @5 {np.mean(np.array(nm) <= 5):.3f} @20 {np.mean(np.array(nm) <= 20):.3f}", flush=True)
pickle.dump(dict(tag=tag, args=vars(args), results=results), open(out_file + ".tmp", "wb")); os.replace(out_file + ".tmp", out_file)
print("saved", out_file)
