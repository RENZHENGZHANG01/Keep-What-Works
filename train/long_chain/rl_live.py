"""Live group-relative policy optimisation: the reward of train_rl.py / train_rl_qwen.py (potential gain, edit cost, protection penalty mu, success bonus, main oracle PB3 + transported TF-A),
but trajectories run in the LIVE environment (any chain length up to n_sites, oracle in the loop). Start = long-chain round-3 checkpoint of the same seed.
usage: rl_live.py FAMILY SEED [--init PATH] [--iters N] [--out PATH]"""
import argparse, os, sys, time, copy
import multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from engine import *

ap = argparse.ArgumentParser()
ap.add_argument("family"); ap.add_argument("seed", type=int)
ap.add_argument("--init", default=""); ap.add_argument("--out", default="")
ap.add_argument("--iters", type=int, default=0); ap.add_argument("--tasks", type=int, default=0); ap.add_argument("--G", type=int, default=0)
ap.add_argument("--lr", type=float, default=0.0); ap.add_argument("--head_lr", type=float, default=1e-4)
ap.add_argument("--kl", type=float, default=0.02); ap.add_argument("--mu", type=float, default=1.0); ap.add_argument("--ent", type=float, default=0.02)
ap.add_argument("--edit_cost", type=float, default=0.05); ap.add_argument("--bonus", type=float, default=5.0); ap.add_argument("--reach_frac", type=float, default=0.5)
ap.add_argument("--small_frac", type=float, default=0.25); ap.add_argument("--eval_every", type=int, default=0); ap.add_argument("--val_tasks", type=int, default=500)
ap.add_argument("--chunk", type=int, default=32); ap.add_argument("--workers", type=int, default=14); ap.add_argument("--device", default="cuda")
ap.add_argument("--save_every", type=int, default=25)
args = ap.parse_args()
GR = args.family == "graph"
ITERS = args.iters or (1000 if GR else 400); TASKS = args.tasks or (48 if GR else 32); GG = args.G or (16 if GR else 8)
LR = args.lr or (3e-5 if GR else 1e-5); EVAL_EVERY = args.eval_every or (250 if GR else 100)
init = args.init or f"{DEEP_ROOT}/ei/{args.family}_s{args.seed}_r3.pt"
out = args.out or f"{DEEP_ROOT}/rl/{args.family}_s{args.seed}.pt"
os.makedirs(os.path.dirname(out), exist_ok=True)
if os.path.exists(out + ".done"):
    print("already done", out); sys.exit(0)
pool = mp.Pool(args.workers)

import torch
from kww.tasks import load_split, sample_goal, get_scales, ETA
from kww.policy import masked_logits, collate_states
from kww.live import LiveEnv, OracleCPU
from kww.paths import ORACLE_TFA

dev = args.device
torch.manual_seed(args.seed + 5); np.random.seed(args.seed + 5)
net, ck, is_text, deep = load_net(init, dev, grad_ckpt=True)
assert deep, "live RL starts from a long-chain (expert-iteration) checkpoint"
scales, mu_p, sd_p = get_scales("pb")
ctx = dict(is_text=is_text, deep=True, scales=scales, mu=mu_p, sd=sd_p, device=dev)
if GR:
    ref = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0)
else:
    ref, _, _, _ = load_net(init, dev, grad_ckpt=False)
    heads = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith(("site_head", "site_emb", "frag_head"))]
    lora = [p for n, p in net.named_parameters() if p.requires_grad and "lora_" in n]
    opt = torch.optim.AdamW([dict(params=lora, lr=LR), dict(params=heads, lr=args.head_lr)], weight_decay=0.0)
for p in ref.parameters(): p.requires_grad_(False)
AC = dict(device_type="cuda" if dev == "cuda" else "cpu", dtype=torch.bfloat16)
scorer = OracleCPU(dev, partner=ORACLE_TFA)           # TF-A partner in training; TF-B stays held out
tr_trees = load_split("train", "pb", pattern="0*", light=True); va_trees = load_split("val", "pb", light=True)
big = [i for i, t in enumerate(tr_trees) if len(t.t["site_ids"]) >= 3]; small = [i for i, t in enumerate(tr_trees) if len(t.t["site_ids"]) < 3]
rng = np.random.default_rng(args.seed + 777)
print(f"RL {args.family} s{args.seed}: init {init}; iters {ITERS} tasks {TASKS} G {GG} lr {LR}; train parents {len(tr_trees)} (>=3 sites {len(big)})", flush=True)

vrng = np.random.default_rng(123)
val_tasks = []
for _ in range(args.val_tasks):
    tr = va_trees[int(vrng.integers(len(va_trees)))]
    val_tasks.append((tr, sample_goal(tr.f0, scales, vrng)))
BUD = [1, 2, 5, 10, 20]


def evaluate():
    net.eval()
    q = eval_tasks(net, ctx, pool, scorer, val_tasks, B=20, robust=True, seed=1)
    return np.array([(q <= b).mean() for b in BUD])


def sample_task():
    while True:
        i = int(rng.choice(small if (small and rng.random() < args.small_frac) else big)); tr = tr_trees[i]
        goal = sample_goal(tr.f0, scales, rng, keep_h=float(rng.choice([1.0, 2.0, 3.0])), win=float(rng.choice([1.0, 2.0, 3.0])))
        ok = goal.ok(tr.vals); ok[0] = False
        if ok.any() or rng.random() < args.reach_frac:
            return tr, goal


class Traj(Item):
    __slots__ = ("ti", "R", "done", "edits", "rec")


def dist2(it, node):
    pb, tb = node_pair(it, node)
    return np.maximum(it.goal.dist(pb, scales), it.goal.dist(it.f0 + (np.asarray(tb) - np.asarray(it.vals)), scales))


def trans_reward(it, nb, na):
    db, da = dist2(it, nb), dist2(it, na); req = list(it.goal.req)
    pb_, pa_ = -db[req].max() - ETA * db[req].mean(), -da[req].max() - ETA * da[req].mean()
    return (pa_ - pb_) - args.edit_cost - args.mu * sum(da[j] for j in req if db[j] == 0.0)


def rollout(tasks):
    items, envs = [], []
    for ti, (tr, goal) in enumerate(tasks):
        env0 = LiveEnv(tr.t, None); aud0 = scorer.score([tr.t["parent"]])[0][1]
        for g in range(GG):
            it = Traj(env0, goal, tr.f0, aud0, np.random.default_rng(int(rng.integers(2 ** 62))))
            it.ti, it.R, it.done, it.edits, it.rec = ti, 0.0, False, 0, []; items.append(it)
    recs = []
    for it in items: it.cur = it.env.root_node
    while True:
        act = [it for it in items if not it.done]
        if not act:
            break
        res, feats = sample_step(act, pool, net, ctx)
        score_nodes([(it, n) for it, (kind, a, n) in zip(act, res)], scorer, None)
        for it, (kind, a, n), ft in zip(act, res, feats):
            if kind == "none":
                it.done = True; continue
            recs.append((ft[0], ft[1], ft[2], ft[3], int(a))); it.rec.append(len(recs) - 1)
            if kind == "stop":
                it.done = True; continue
            it.R += trans_reward(it, it.cur, n); it.edits += 1; it.cur = n
            if not it.env.can_extend(n): it.done = True
    return items, recs


def update(items, recs):
    ntask = len(items) // GG
    R = np.array([it.R + (args.bonus if all(dist2(it, it.cur)[j] == 0 for j in it.goal.req) else 0.0) for it in items])
    A = ((R.reshape(ntask, GG) - R.reshape(ntask, GG).mean(1, keepdims=True)) / (R.reshape(ntask, GG).std(1, keepdims=True) + 1e-4)).reshape(-1)
    adv = np.zeros(len(recs), np.float32)
    for k, it in enumerate(items):
        for r in it.rec: adv[r] = A[k]
    net.train(); opt.zero_grad(set_to_none=True); n = len(recs); klt = 0.0
    CH = 1024 if GR else args.chunk
    for j in range(0, n, CH):
        ch = recs[j:j + CH]
        mask = torch.from_numpy(np.stack([c[2] for c in ch])).to(dev); allow = torch.tensor([c[3] for c in ch], device=dev)
        act = torch.tensor([c[4] for c in ch], device=dev); ad = torch.from_numpy(adv[j:j + CH]).to(dev)
        with torch.autocast(**AC):
            if GR:
                b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in collate_states([c[0] for c in ch]).items()}
                gf = torch.from_numpy(np.stack([c[1] for c in ch])).to(dev)
                lg = net(b, gf)
                with torch.no_grad(): lr_ = ref(b, gf)
            else:
                from kww.qwenpolicy import build_text
                texts = [build_text(c[0], c[1], 1 if c[1][22] > 0.5 else 0) for c in ch]
                lg = net.raw_logits(texts)
                with torch.no_grad(): lr_ = ref.raw_logits(texts)
        lp = torch.log_softmax(masked_logits(lg.float(), mask, allow), -1); lpr = torch.log_softmax(masked_logits(lr_.float(), mask, allow), -1)
        kl = (lp.exp() * (lp - lpr)).sum(-1); ent = -(lp.exp() * lp.clamp(min=-30)).sum(-1)
        loss = (-(ad * lp.gather(1, act[:, None]).squeeze(1)) + args.kl * kl - args.ent * ent).sum() / n
        loss.backward(); klt += kl.sum().item()
    torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0); opt.step()
    return klt / n


last = out + ".last"; it0 = 0; best = -1.0; hist = []
if os.path.exists(last):
    st = torch.load(last, map_location="cpu", weights_only=False)
    if GR:
        net.load_state_dict(st["net"])
    else:
        net.load_trainable(st["net"])
    opt.load_state_dict(st["opt"]); it0, best, hist = st["it"], st["best"], st["hist"]; rng = np.random.default_rng(args.seed + 777 + it0)
    print("resumed at iteration", it0, flush=True)
else:
    s0 = evaluate(); print("init val robust success@", BUD, np.round(s0, 3), flush=True)
    best = float(np.mean(s0[[0, 2, 4]])); hist.append((0, s0.tolist()))
    save_net(net, ck, out, is_text, rl_iter=0, val=s0)
t0 = time.time()
for it in range(it0 + 1, ITERS + 1):
    tasks = [sample_task() for _ in range(TASKS)]
    net.eval(); items, recs = rollout(tasks)
    kl = update(items, recs)
    succ = np.mean([all(dist2(i, i.cur)[j] == 0 for j in i.goal.req) for i in items]); ret = np.mean([i.R for i in items]); ed = np.mean([i.edits for i in items])
    if it % 5 == 0:
        print(f"it {it} succ {succ:.3f} return {ret:.3f} edits {ed:.2f} recs {len(recs)} kl {kl:.4f} {time.time() - t0:.0f}s", flush=True)
    if it % EVAL_EVERY == 0 or it == ITERS:
        sa = evaluate(); score = float(np.mean(sa[[0, 2, 4]])); hist.append((it, sa.tolist()))
        print(f"== it {it} val robust success@{BUD} = {np.round(sa, 3)}", flush=True)
        if score > best:
            best = score; save_net(net, ck, out, is_text, rl_iter=it, val=sa); print("saved best", flush=True)
    if it % args.save_every == 0:
        sd = net.state_dict() if GR else net.trainable_state()
        torch.save(dict(net={k: v.detach().cpu() for k, v in sd.items()}, opt=opt.state_dict(), it=it, best=best, hist=hist), last + ".tmp"); os.replace(last + ".tmp", last)
open(out + ".done", "w").write("done\n")
print("done; best", best, flush=True)
