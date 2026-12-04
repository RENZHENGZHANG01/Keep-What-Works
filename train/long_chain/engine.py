"""Shared machinery of long-chain training: model loading, batched live policy step with exact legality by rejection, live evaluation.
Import order matters: create the multiprocessing Pool BEFORE importing torch/CUDA (workers are forked)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from kww.live import N_FRAG
from kww.paths import DEEP as DEEP_ROOT, families

INIT = {"graph": families()["graph_sft"], "qwen": families()["qwen_sft"]}


def load_net(path, device, grad_ckpt=False):
    """-> net (eval mode), checkpoint dict, is_text, deep flag."""
    import torch
    from kww.policy import Policy
    ck = torch.load(path, map_location="cpu", weights_only=False)
    is_text = ck.get("kind") == "qwen"
    if is_text:
        from kww.qwenpolicy import QwenPolicy
        net = QwenPolicy(ck["path"], ck["lora_r"], ck["lora_alpha"], dev=device, grad_ckpt=grad_ckpt)
        net.load_trainable(ck["trainable"])
    else:
        net = Policy(ck["d"], ck["layers"]).to(device); net.load_state_dict(ck["state"])
    return net.eval(), ck, is_text, bool(ck.get("deep", False))


def save_net(net, ck, path, is_text, **extra):
    import torch
    new = dict(ck, **extra)
    if is_text:
        new["trainable"] = net.trainable_state()
    else:
        new["state"] = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    torch.save(new, path + ".tmp"); os.replace(path + ".tmp", path)


class Item:
    """one live walker: a task's environment + the node it currently stands on."""
    __slots__ = ("env", "cur", "goal", "f0", "vals", "rng", "greedy", "tag")

    def __init__(self, env, goal, f0, vals, rng, tag=None):
        self.env, self.goal, self.f0, self.vals, self.rng, self.tag = env, goal, f0, vals, rng, tag
        self.cur = env.root_node; self.greedy = False

    def cur_vals(self):
        return self.f0 if self.cur.psmiles == self.env.root else self.env.vals[self.cur.psmiles][0]


def featurize(it, ctx):
    """(state, gf, mask, allow) of the item's current node."""
    from kww.policy import goal_feats, state_arrays, MAX_SITES
    n, env = it.cur, it.env
    if ctx["is_text"]:
        from kww.qwenpolicy import tagged_smiles
        st = tagged_smiles(n.mapped, env.site_ids, n.used)
    else:
        st = state_arrays(n.mapped, env.site_ids, n.used)
    gf = goal_feats(it.goal, it.f0, it.cur_vals(), ctx["scales"], ctx["mu"], ctx["sd"], min(n.depth, 1), True, depth=n.depth if ctx["deep"] else 0)
    m = np.zeros((MAX_SITES, N_FRAG), bool)
    for si, sid in enumerate(env.site_ids):
        if sid not in n.used:
            m[si, :] = True
    return st, gf, m, n.depth >= 1


def sample_step(items, pool, net, ctx, feats=None):
    """One policy step for every item (batched): sample an action (greedy for item.greedy) from the policy restricted to unused sites (+STOP from depth 1),
    re-drawing illegal edits (exact legality by rejection = renormalised over legal edits). Returns list of (kind, action, child) with kind in stop/node/none."""
    import torch
    from kww.policy import N_ACT, STOP
    from kww.evalpol import _forward
    from kww.live import edit_job
    dev = ctx["device"]
    feats = feats or [featurize(it, ctx) for it in items]
    probs = np.zeros((len(items), N_ACT), np.float32)
    with torch.no_grad():
        for c0 in range(0, len(items), 256):
            f = feats[c0:c0 + 256]
            probs[c0:c0 + 256] = _forward(net, [x[0] for x in f], [x[1] for x in f], [x[2] for x in f], [x[3] for x in f], dev, 1.0).exp().cpu().numpy()
    orders = []
    for it, p in zip(items, probs):
        legal = p > 0
        if it.greedy:
            o = np.argsort(-p, kind="stable")
        else:
            key = np.where(legal, np.log(np.maximum(p, 1e-30)) + it.rng.gumbel(size=N_ACT), -np.inf)
            o = np.argsort(-key, kind="stable")
        orders.append(o[: int(legal.sum())])
    res = [None] * len(items); pos = [0] * len(items); pend = list(range(len(items))); blk = ctx.get("cand_block", 4)
    while pend:
        jobs, who = [], []
        for i in pend:
            for a in orders[i][pos[i]: pos[i] + blk]:
                a = int(a)
                if a == STOP:
                    who.append((i, a, -1, -1)); jobs.append(None)
                else:
                    si, fi = divmod(a, N_FRAG); who.append((i, a, si, fi)); jobs.append(items[i].env.job(items[i].cur, si, fi))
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
                    res[i] = ("stop", STOP, None); done_i = True; break
                if o is not None:
                    res[i] = ("node", a, items[i].env.ingest(items[i].cur, si, fi, o)); done_i = True; break
            if not done_i:
                pos[i] += blk
                if pos[i] >= len(orders[i]):
                    res[i] = ("none", -1, None)
                else:
                    npend.append(i)
        pend = npend
    return res, feats


def score_nodes(pairs, scorer, B=None):
    """pairs: [(item, node)] -> registers values for nodes not yet scored (respecting the query budget B on item.env)."""
    new, who = [], []
    for it, n in pairs:
        if n is not None and n.psmiles not in it.env.vals and (B is None or it.env.n_queries < B) and n.psmiles != it.env.root:
            new.append(n.psmiles); who.append((it, n))
    if new:
        sc = scorer.score(new)
        for (it, n), (pb, tb) in zip(who, sc):
            it.env.record(n, pb, tb)


def node_pair(it, node):
    """(main values, partner values) of a node; root = (f0, partner root) with `it.vals` holding the partner root values."""
    if node.psmiles == it.env.root:
        return it.f0, it.vals
    v = it.env.vals[node.psmiles]
    return v[0], v[1]


def robust_ok(it, node, robust):
    pb, tb = node_pair(it, node)
    ok = bool(it.goal.ok(pb))
    if robust:
        ok = ok and bool(it.goal.ok(it.f0 + (np.asarray(tb) - np.asarray(it.vals))))
    return ok


def eval_tasks(net, ctx, pool, scorer, tasks, B=20, robust=False, seed=0, chunk=128, iter_max=300):
    """Live evaluation on tasks [(tree, goal)] (any chain length, K=n_sites): restart-from-parent rollouts (first greedy, then sampled), 'latest' continuation, stop at the first success.
    Returns array of first-success query counts (inf = none within B). Same query accounting as run_editor_live.py (distinct non-parent structures)."""
    from kww.live import LiveEnv
    out = np.full(len(tasks), np.inf)
    for c0 in range(0, len(tasks), chunk):
        runs = []
        for j, (tr, goal) in enumerate(tasks[c0:c0 + chunk]):
            it = Item(LiveEnv(tr.t, None), goal, tr.f0, scorer.score([tr.t["parent"]])[0][1], np.random.default_rng(seed * 10 ** 6 + c0 + j))
            it.cur = None; it.tag = dict(nroll=0, iters=0, done=False, k=c0 + j)
            runs.append(it)
        while True:
            act = [r for r in runs if not r.tag["done"]]
            if not act:
                break
            for r in act:
                if r.cur is None:
                    r.cur = r.env.root_node; r.tag["nroll"] += 1; r.greedy = r.tag["nroll"] == 1
            res, _ = sample_step(act, pool, net, ctx)
            score_nodes([(r, n) for r, (kind, a, n) in zip(act, res)], scorer, B)
            for r, (kind, a, n) in zip(act, res):
                r.tag["iters"] += 1
                if kind == "node" and n.psmiles in r.env.vals and robust_ok(r, n, robust) and np.isinf(out[r.tag["k"]]):
                    out[r.tag["k"]] = r.env.n_queries; r.tag["done"] = True; continue
                if r.env.n_queries >= B or r.tag["iters"] >= iter_max:
                    r.tag["done"] = True; continue
                r.cur = None if kind != "node" else (n if r.env.can_extend(n) else None)
    return out
