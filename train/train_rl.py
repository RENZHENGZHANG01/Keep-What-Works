"""Two-oracle group-relative policy optimisation of the graph editor on the tabulated two-edit trees (GPU).
usage: train_rl.py --seed S   (starts from graph_sft_s<seed>.pt, writes graph_rl_s<seed>.pt; partner oracle TF-A, 2000 iterations)"""
import argparse, os, sys, time, glob, pickle, random, copy
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import CKPT, DATA
from kww.tasks import load_split, sample_goal, ETA
from kww.policy import *
from kww.evalpol import rollout_queries, success_at

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="pb")
ap.add_argument("--init", default=None)       # default: <ckpt dir>/graph_sft_s<seed>.pt
ap.add_argument("--out", default=None)        # default: <ckpt dir>/graph_rl_s<seed>.pt
ap.add_argument("--iters", type=int, default=2000)
ap.add_argument("--tasks", type=int, default=48)
ap.add_argument("--G", type=int, default=16)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--kl", type=float, default=0.02)
ap.add_argument("--mu", type=float, default=1.0, help="protection penalty weight (0 = ablation)")
ap.add_argument("--edit_cost", type=float, default=0.05)
ap.add_argument("--bonus", type=float, default=5.0)
ap.add_argument("--reach_frac", type=float, default=0.9)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--eval_every", type=int, default=250)
ap.add_argument("--val_tasks", type=int, default=1500)
ap.add_argument("--max_parents", type=int, default=0)
ap.add_argument("--device", default="cuda")
ap.add_argument("--pattern", default="0*", help="shard glob after train_ (0* = the original training parents)")
ap.add_argument("--feedback", type=int, default=1)
ap.add_argument("--ent", type=float, default=0.02)
ap.add_argument("--robust_tag", default="tfa", help="partner oracle tag: reward/success require BOTH oracles (partner change transported to main parent)")
args = ap.parse_args()
args.init = args.init or f"{CKPT}/graph_sft_s{args.seed}.pt"; args.out = args.out or f"{CKPT}/graph_rl_s{args.seed}.pt"
torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
dev = args.device
ck = torch.load(args.init, map_location="cpu", weights_only=False)
scales, mu_p, sd_p, feedback = ck["scales"], ck["mu"], ck["sd"], bool(ck["feedback"])


def load_states(split, limit):
    out = []
    for f in sorted(glob.glob(f"{DATA}/states/{split}_{args.pattern if split=='train' else '*'}.pkl")):
        if os.path.exists(f"{DATA}/values_{args.tag}/{os.path.basename(f)[:-4]}.npy"):
            out += pickle.load(open(f, "rb"))
        if limit and len(out) >= limit: break
    return out[:limit] if limit else out


tr_trees = load_split("train", args.tag, args.max_parents or None, pattern=args.pattern); tr_states = load_states("train", args.max_parents or None)
va_trees = load_split("val", args.tag); va_states = load_states("val", None)
aud = load_split("train", args.robust_tag, args.max_parents or None, pattern=args.pattern) if args.robust_tag else None
if aud is not None: assert len(aud) == len(tr_trees) and all(a.n_nodes == b.n_nodes for a, b in zip(aud, tr_trees))
net = Policy(ck["d"], ck["layers"]).to(dev)
net.load_state_dict(ck["state"])
ref = copy.deepcopy(net).eval()
for p in ref.parameters(): p.requires_grad_(False)
opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0)
rng = np.random.default_rng(args.seed + 777)
visited = set()   # distinct (parent, node) structures whose oracle value an online run would have queried
print(f"train parents {len(tr_trees)}; feedback={feedback}; mu={args.mu}", flush=True)


def sample_task():
    while True:
        i = int(rng.integers(len(tr_trees)))
        tr = tr_trees[i]
        goal = sample_goal(tr.f0, scales, rng, keep_h=float(rng.choice([1.0, 2.0, 3.0])), win=float(rng.choice([1.0, 2.0, 3.0])))
        ok = goal.ok(tr.vals); ok[0] = False
        if ok.any() or rng.random() > args.reach_frac:
            return tr, goal, i


def dist_at(goal, i, node):
    """capped distances at a node; robust mode = max over main oracle and transported partner oracle"""
    tr = tr_trees[i]; d = goal.dist(tr.vals[node], scales)
    if aud is not None:
        d = np.maximum(d, goal.dist(tr.f0 + aud[i].vals[node] - aud[i].vals[0], scales))
    return d


def trans_reward_nodes(goal, i, nb, na, nedit_cost):
    db, da = dist_at(goal, i, nb), dist_at(goal, i, na); req = list(goal.req)
    pb, pa = -db[req].max() - ETA * db[req].mean(), -da[req].max() - ETA * da[req].mean()
    prot = [j for j in req if db[j] == 0.0]
    return (pa - pb) - nedit_cost - args.mu * sum(da[j] for j in prot)


def trans_reward(goal, vb, va, nedit_cost):
    """potential delta - edit cost - mu * sum of distances of props that were satisfied before this edit."""
    db, da = goal.dist(vb, scales), goal.dist(va, scales)
    req = list(goal.req)
    pb, pa = -db[req].max() - ETA * db[req].mean(), -da[req].max() - ETA * da[req].mean()
    prot = [j for j in req if db[j] == 0.0]
    return (pa - pb) - nedit_cost - args.mu * sum(da[j] for j in prot)


def to_dev(b): return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}


@torch.no_grad()
def fwd_probs(model, states, gfs, masks, allow):
    out = []
    for j in range(0, len(states), 1024):
        b = to_dev(collate_states(states[j:j + 1024]))
        gf = torch.from_numpy(np.stack(gfs[j:j + 1024])).to(dev)
        lg = masked_logits(model(b, gf).float(), torch.from_numpy(np.stack(masks[j:j + 1024])).to(dev), torch.tensor(allow[j:j + 1024], device=dev))
        out.append(torch.softmax(lg, -1).cpu().numpy())
    return np.concatenate(out)


def rollout(tasks):
    """Returns visited-state records and per-trajectory returns / success flags."""
    net.eval()
    G = args.G
    p1 = fwd_probs(net, [tr_states[i]["x0"] for _, _, i in tasks],
                   [goal_feats(g, tr.f0, tr.vals[0], scales, mu_p, sd_p, 0, feedback) for tr, g, _ in tasks],
                   [legal_mask_step1(tr) for tr, _, _ in tasks], [False] * len(tasks))
    recs = []   # (state, gf, mask, allow, action, traj_id)
    traj = []   # per trajectory: dict(task, R, succ)
    pend = []
    for ti, (tr, g, i) in enumerate(tasks):
        p = p1[ti] / p1[ti].sum()
        acts = rng.choice(N_ACT, G, p=p)
        kmap = {(int(s), int(f)): k for k, (s, f) in enumerate(zip(tr.t["t1_site"], tr.t["t1_frag"]))}
        for a in acts:
            k = kmap[(a // N_FRAG, a % N_FRAG)]
            tj = len(traj)
            traj.append(dict(task=ti, R=0.0, succ=False, edits=1, k=k))
            recs.append((tr_states[i]["x0"], goal_feats(g, tr.f0, tr.vals[0], scales, mu_p, sd_p, 0, feedback), legal_mask_step1(tr), False, int(a), tj))
            visited.add((i, int(tr.t["t1_node"][k])))
            traj[tj]["R"] += trans_reward_nodes(g, i, 0, int(tr.t["t1_node"][k]), args.edit_cost)
            pend.append((tj, ti, k))
    # step 2
    sts, gfs, msks = [], [], []
    for tj, ti, k in pend:
        tr, g, i = tasks[ti]
        v1 = tr.vals[tr.t["t1_node"][k]]
        sts.append(tr_states[i]["d1"][k]); gfs.append(goal_feats(g, tr.f0, v1, scales, mu_p, sd_p, 1, feedback)); msks.append(legal_mask_step2(tr, k))
    p2 = fwd_probs(net, sts, gfs, msks, [True] * len(sts))
    for (tj, ti, k), st, gf, mk, pp in zip(pend, sts, gfs, msks, p2):
        tr, g, i = tasks[ti]
        pp = pp / pp.sum(); a2 = int(rng.choice(N_ACT, p=pp))
        recs.append((st, gf, mk, True, a2, tj))
        n1 = tr.t["t1_node"][k]
        if a2 == STOP:
            final_node = int(n1)
        else:
            cont = tr.continuations(k)
            ix = next(ix for ix in cont if tr.t["t2_site"][ix] == a2 // N_FRAG and tr.t["t2_frag"][ix] == a2 % N_FRAG)
            final_node = int(tr.t["t2_node"][ix]); visited.add((i, final_node))
            traj[tj]["R"] += trans_reward_nodes(g, i, int(n1), final_node, args.edit_cost); traj[tj]["edits"] = 2
        traj[tj]["succ"] = bool(all(dist_at(g, i, final_node)[j] == 0 for j in g.req))
        if traj[tj]["succ"]: traj[tj]["R"] += args.bonus
    return recs, traj


def update(recs, traj, ntask):
    G = args.G
    R = np.array([t["R"] for t in traj]).reshape(ntask, G)
    A = ((R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + 1e-4)).reshape(-1)
    net.train(); opt.zero_grad(set_to_none=True)
    n = len(recs); tot_kl = 0.0; tot_loss = 0.0
    for j in range(0, n, 1024):
        ch = recs[j:j + 1024]
        b = to_dev(collate_states([c[0] for c in ch]))
        gf = torch.from_numpy(np.stack([c[1] for c in ch])).to(dev)
        mask = torch.from_numpy(np.stack([c[2] for c in ch])).to(dev); allow = torch.tensor([c[3] for c in ch], device=dev)
        act = torch.tensor([c[4] for c in ch], device=dev); adv = torch.tensor([A[c[5]] for c in ch], device=dev, dtype=torch.float32)
        with torch.autocast(device_type="cuda" if dev == "cuda" else "cpu", dtype=torch.bfloat16):
            lg = net(b, gf)
            with torch.no_grad(): lr_ = ref(b, gf)
        lp = torch.log_softmax(masked_logits(lg.float(), mask, allow), -1)
        lpr = torch.log_softmax(masked_logits(lr_.float(), mask, allow), -1)
        kl = (lp.exp() * (lp - lpr)).sum(-1)
        pg = -(adv * lp.gather(1, act[:, None]).squeeze(1))
        ent = -(lp.exp() * lp.clamp(min=-30)).sum(-1)
        loss = (pg + args.kl * kl - args.ent * ent).sum() / n
        loss.backward(); tot_kl += kl.sum().item(); tot_loss += pg.sum().item()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return tot_loss / n, tot_kl / n


vrng = np.random.default_rng(123)
val_tasks = []
for i, tr in enumerate(va_trees):
    for _ in range(max(1, args.val_tasks // len(va_trees))):
        val_tasks.append((tr, sample_goal(tr.f0, scales, vrng), i))
val_tasks = val_tasks[:args.val_tasks]
if args.robust_tag:   # validate and select with the robust criterion (both oracles) so robust training is not discarded
    va_aud = load_split("val", args.robust_tag)
    assert len(va_aud) == len(va_trees)
    for tr, g, i in val_tasks:
        g.extra = g.ok(tr.f0 + va_aud[i].vals - va_aud[i].vals[0])
BUD = [1, 2, 5, 10, 20, 50]


def evaluate():
    q = rollout_queries(net, val_tasks, va_states, scales, mu_p, sd_p, feedback=feedback, n_roll=24, dev=dev)
    return success_at(q, BUD)


s0 = evaluate(); print("init val success@", BUD, np.round(s0, 3), flush=True)
best, t0 = float(np.mean(s0[[0, 2, 4]])), time.time()
torch.save(dict(ck, state=net.state_dict(), val=s0, rl_iter=0), args.out)
for it in range(1, args.iters + 1):
    tasks = [sample_task() for _ in range(args.tasks)]
    recs, traj = rollout(tasks)
    pl, kl = update(recs, traj, len(tasks))
    succ = np.mean([t["succ"] for t in traj]); ret = np.mean([t["R"] for t in traj]); ed = np.mean([t["edits"] for t in traj])
    if it % 10 == 0:
        print(f"it {it} succ {succ:.3f} return {ret:.3f} edits {ed:.2f} kl {kl:.4f} oracle_queries {len(visited)} {time.time()-t0:.0f}s", flush=True)
    if it % args.eval_every == 0:
        sa = evaluate(); score = float(np.mean(sa[[0, 2, 4]]))
        print(f"== it {it} val success@{BUD} = {np.round(sa,3)}", flush=True)
        if score > best:
            best = score; torch.save(dict(ck, state=net.state_dict(), val=sa, rl_iter=it), args.out); print("saved", flush=True)
