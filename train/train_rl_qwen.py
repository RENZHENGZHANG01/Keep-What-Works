"""Two-oracle group-relative policy optimisation of the language editor on the tabulated two-edit trees (GPU); same tasks, reward and validation as train_rl.py.
usage: train_rl_qwen.py --seed S   (starts from qwen_sft_s<seed>.pt, writes qwen_rl_s<seed>.pt; partner oracle TF-A, 800 iterations)"""
import argparse, os, sys, time, random
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import CKPT
from kww.tasks import load_split, sample_goal, get_scales, ETA
from kww.policy import (N_ACT, N_FRAG, STOP, goal_feats, legal_mask_step1, legal_mask_step2, masked_logits)
from kww.qwenpolicy import QwenPolicy, TextStates, build_text
from kww.evalpol import rollout_queries, success_at, _forward

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="pb"); ap.add_argument("--init", default=None); ap.add_argument("--out", default=None)   # defaults: <ckpt dir>/qwen_sft_s<seed>.pt, qwen_rl_s<seed>.pt
ap.add_argument("--iters", type=int, default=800); ap.add_argument("--tasks", type=int, default=32); ap.add_argument("--G", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-5); ap.add_argument("--head_lr", type=float, default=1e-4)
ap.add_argument("--kl", type=float, default=0.02); ap.add_argument("--mu", type=float, default=1.0); ap.add_argument("--ent", type=float, default=0.02)
ap.add_argument("--edit_cost", type=float, default=0.05); ap.add_argument("--bonus", type=float, default=5.0); ap.add_argument("--reach_frac", type=float, default=0.9)
ap.add_argument("--robust_tag", default="tfa"); ap.add_argument("--pattern", default="0*"); ap.add_argument("--max_parents", type=int, default=0)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--eval_every", type=int, default=100); ap.add_argument("--val_tasks", type=int, default=600)
ap.add_argument("--chunk", type=int, default=32); ap.add_argument("--device", default="cuda"); ap.add_argument("--no_gc", action="store_true")
args = ap.parse_args()
args.init = args.init or f"{CKPT}/qwen_sft_s{args.seed}.pt"; args.out = args.out or f"{CKPT}/qwen_rl_s{args.seed}.pt"
torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
dev = args.device
ck = torch.load(args.init, map_location="cpu", weights_only=False)
scales, mu_p, sd_p = get_scales(args.tag); feedback = bool(ck["feedback"])
tr_trees = load_split("train", args.tag, args.max_parents or None, pattern=args.pattern); va_trees = load_split("val", args.tag)
aud = load_split("train", args.robust_tag, args.max_parents or None, pattern=args.pattern) if args.robust_tag else None
va_aud = load_split("val", args.robust_tag) if args.robust_tag else None
if aud is not None:
    assert len(aud) == len(tr_trees) and all(a.n_nodes == b.n_nodes for a, b in zip(aud, tr_trees))
    assert len(va_aud) == len(va_trees)
tr_states, va_states = TextStates(tr_trees), TextStates(va_trees)


def make(grad):
    m = QwenPolicy(ck["path"], ck["lora_r"], ck["lora_alpha"], dev=dev, grad_ckpt=grad and not args.no_gc)
    m.load_trainable(ck["trainable"]); return m


net, ref = make(True), make(False)
ref.eval()
for p in ref.parameters(): p.requires_grad_(False)
heads = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith(("site_head", "site_emb", "frag_head"))]
lora = [p for n, p in net.named_parameters() if p.requires_grad and "lora_" in n]
opt = torch.optim.AdamW([dict(params=lora, lr=args.lr), dict(params=heads, lr=args.head_lr)], weight_decay=0.0)
rng = np.random.default_rng(args.seed + 777); visited = set()
AC = dict(device_type="cuda" if dev == "cuda" else "cpu", dtype=torch.bfloat16)
print(f"train parents {len(tr_trees)}; robust={bool(aud)}; feedback={feedback}; mu={args.mu}", flush=True)


def sample_task():
    while True:
        i = int(rng.integers(len(tr_trees))); tr = tr_trees[i]
        goal = sample_goal(tr.f0, scales, rng, keep_h=float(rng.choice([1.0, 2.0, 3.0])), win=float(rng.choice([1.0, 2.0, 3.0])))
        ok = goal.ok(tr.vals); ok[0] = False
        if ok.any() or rng.random() > args.reach_frac: return tr, goal, i


def dist_at(goal, i, node):
    tr = tr_trees[i]; d = goal.dist(tr.vals[node], scales)
    if aud is not None: d = np.maximum(d, goal.dist(tr.f0 + aud[i].vals[node] - aud[i].vals[0], scales))
    return d


def trans_reward(goal, i, nb, na):
    db, da = dist_at(goal, i, nb), dist_at(goal, i, na); req = list(goal.req)
    pb, pa = -db[req].max() - ETA * db[req].mean(), -da[req].max() - ETA * da[req].mean()
    return (pa - pb) - args.edit_cost - args.mu * sum(da[j] for j in req if db[j] == 0.0)


@torch.no_grad()
def probs(states, gfs, masks, allow):
    net.eval(); out = []
    for j in range(0, len(states), 128):
        out.append(_forward(net, states[j:j + 128], gfs[j:j + 128], masks[j:j + 128], allow[j:j + 128], dev).exp().cpu().numpy())
    return np.concatenate(out)


def rollout(tasks):
    G = args.G
    gf0 = [goal_feats(g, tr.f0, tr.vals[0], scales, mu_p, sd_p, 0, feedback) for tr, g, _ in tasks]
    p1 = probs([tr_states[i]["x0"] for _, _, i in tasks], gf0, [legal_mask_step1(tr) for tr, _, _ in tasks], [False] * len(tasks))
    recs, traj, pend = [], [], []
    for ti, (tr, g, i) in enumerate(tasks):
        p = p1[ti] / p1[ti].sum(); acts = rng.choice(N_ACT, G, p=p)
        kmap = {(int(s), int(f)): k for k, (s, f) in enumerate(zip(tr.t["t1_site"], tr.t["t1_frag"]))}
        for a in acts:
            k = kmap[(a // N_FRAG, a % N_FRAG)]; tj = len(traj); traj.append(dict(R=0.0, succ=False, edits=1))
            recs.append((tr_states[i]["x0"], gf0[ti], legal_mask_step1(tr), False, int(a), tj, 0))
            n1 = int(tr.t["t1_node"][k]); visited.add((i, n1)); traj[tj]["R"] += trans_reward(g, i, 0, n1); pend.append((tj, ti, k))
    sts = [tr_states[tasks[ti][2]]["d1"][k] for _, ti, k in pend]
    gfs = [goal_feats(tasks[ti][1], tasks[ti][0].f0, tasks[ti][0].vals[tasks[ti][0].t["t1_node"][k]], scales, mu_p, sd_p, 1, feedback) for _, ti, k in pend]
    msk = [legal_mask_step2(tasks[ti][0], k) for _, ti, k in pend]
    p2 = probs(sts, gfs, msk, [True] * len(pend))
    for (tj, ti, k), st, gf, mk, pp in zip(pend, sts, gfs, msk, p2):
        tr, g, i = tasks[ti]; pp = pp / pp.sum(); a2 = int(rng.choice(N_ACT, p=pp))
        recs.append((st, gf, mk, True, a2, tj, 1)); n1 = int(tr.t["t1_node"][k])
        if a2 == STOP: final = n1
        else:
            ix = next(ix for ix in tr.continuations(k) if tr.t["t2_site"][ix] == a2 // N_FRAG and tr.t["t2_frag"][ix] == a2 % N_FRAG)
            final = int(tr.t["t2_node"][ix]); visited.add((i, final)); traj[tj]["R"] += trans_reward(g, i, n1, final); traj[tj]["edits"] = 2
        traj[tj]["succ"] = bool(all(dist_at(g, i, final)[j] == 0 for j in g.req))
        if traj[tj]["succ"]: traj[tj]["R"] += args.bonus
    return recs, traj


def update(recs, traj, ntask):
    R = np.array([t["R"] for t in traj]).reshape(ntask, args.G)
    A = ((R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + 1e-4)).reshape(-1)
    net.train(); opt.zero_grad(set_to_none=True); n = len(recs); klt = 0.0
    for j in range(0, n, args.chunk):
        ch = recs[j:j + args.chunk]
        texts = [build_text(c[0], c[1], c[6]) for c in ch]
        mask = torch.from_numpy(np.stack([c[2] for c in ch])).to(dev); allow = torch.tensor([c[3] for c in ch], device=dev)
        act = torch.tensor([c[4] for c in ch], device=dev); adv = torch.tensor([A[c[5]] for c in ch], device=dev, dtype=torch.float32)
        with torch.autocast(**AC):
            raw = net.raw_logits(texts)
            with torch.no_grad(): rraw = ref.raw_logits(texts)
        lp = torch.log_softmax(masked_logits(raw.float(), mask, allow), -1); lpr = torch.log_softmax(masked_logits(rraw.float(), mask, allow), -1)
        kl = (lp.exp() * (lp - lpr)).sum(-1); ent = -(lp.exp() * lp.clamp(min=-30)).sum(-1)
        loss = (-(adv * lp.gather(1, act[:, None]).squeeze(1)) + args.kl * kl - args.ent * ent).sum() / n
        loss.backward(); klt += kl.sum().item()
    torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0); opt.step()
    return klt / n


vrng = np.random.default_rng(123); val_tasks = []
for i, tr in enumerate(va_trees):
    for _ in range(max(1, args.val_tasks // len(va_trees))): val_tasks.append((tr, sample_goal(tr.f0, scales, vrng), i))
val_tasks = val_tasks[:args.val_tasks]
if va_aud is not None:
    for tr, g, i in val_tasks: g.extra = g.ok(tr.f0 + va_aud[i].vals - va_aud[i].vals[0])
BUD = [1, 2, 5, 10, 20, 50]


def evaluate():
    net.eval(); return success_at(rollout_queries(net, val_tasks, va_states, scales, mu_p, sd_p, feedback=feedback, n_roll=12, dev=dev), BUD)


def save(sa, it):
    torch.save(dict(ck, trainable=net.trainable_state(), val=sa, rl_iter=it), args.out)


s0 = evaluate(); print("init val success@", BUD, np.round(s0, 3), flush=True)
best, t0 = float(np.mean(s0[[0, 2, 4]])), time.time(); save(s0, 0)
for it in range(1, args.iters + 1):
    tasks = [sample_task() for _ in range(args.tasks)]
    recs, traj = rollout(tasks); kl = update(recs, traj, len(tasks))
    if it % 5 == 0:
        print(f"it {it} succ {np.mean([t['succ'] for t in traj]):.3f} return {np.mean([t['R'] for t in traj]):.3f} edits {np.mean([t['edits'] for t in traj]):.2f} kl {kl:.4f} oracle_queries {len(visited)} {time.time()-t0:.0f}s", flush=True)
    if it % args.eval_every == 0:
        sa = evaluate(); score = float(np.mean(sa[[0, 2, 4]])); print(f"== it {it} val success@{BUD} = {np.round(sa,3)}", flush=True)
        if score > best: best = score; save(sa, it); print("saved", flush=True)
