"""Supervised learning of the graph editor on the exhaustively labelled two-edit trees (expert distribution e* of the paper; GPU).
usage: train_sft.py --seed S   (12 epochs for 19 fragments, 54 for 40; 6 goals per parent; checkpoint <ckpt dir>/graph_sft_s<seed>.pt)"""
import argparse, os, sys, time, glob, pickle, random
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import CKPT, DATA, LIB
from kww.tasks import load_split, sample_goal
from kww.policy import *
from kww.evalpol import rollout_queries, success_at

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="pb")            # oracle values tag (pb = main oracle PB3)
ap.add_argument("--out", default=None)             # default: <ckpt dir>/graph_sft_s<seed>.pt
ap.add_argument("--feedback", type=int, default=1)
ap.add_argument("--epochs", type=int, default=12 if LIB == "19" else 54)      # same number of training samples for both libraries
ap.add_argument("--goals", type=int, default=6)
ap.add_argument("--bs", type=int, default=512)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--d", type=int, default=192)
ap.add_argument("--layers", type=int, default=5)
ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max_parents", type=int, default=0)
ap.add_argument("--val_tasks", type=int, default=1500)
ap.add_argument("--device", default="cuda")
ap.add_argument("--pattern", default="*", help="shard glob after train_ (default: all training parents)")
ap.add_argument("--aux", type=float, default=0.5)
args = ap.parse_args()
args.out = args.out or f"{CKPT}/graph_sft_s{args.seed}.pt"
os.makedirs(os.path.dirname(args.out), exist_ok=True)
torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
dev = args.device


def load_states(split, limit):
    out = []
    for f in sorted(glob.glob(f"{DATA}/states/{split}_{args.pattern if split=='train' else '*'}.pkl")):
        if os.path.exists(f"{DATA}/values_{args.tag}/{os.path.basename(f)[:-4]}.npy"):
            out += pickle.load(open(f, "rb"))
        if limit and len(out) >= limit: break
    return out[:limit] if limit else out


tr_trees = load_split("train", args.tag, args.max_parents or None, pattern=args.pattern)
tr_states = load_states("train", args.max_parents or None)
va_trees = load_split("val", args.tag); va_states = load_states("val", None)
assert len(tr_trees) == len(tr_states) and len(va_trees) == len(va_states)
from kww.tasks import get_scales
scales, mu, sd = get_scales(args.tag)   # canonical goal scales (same for every run / eval)
print(f"train parents {len(tr_trees)} val {len(va_trees)} scales {scales} mu {mu} sd {sd}", flush=True)


class DS(torch.utils.data.Dataset):
    epoch = 0
    def __len__(self): return len(tr_trees)
    def __getitem__(self, i):
        tr, st = tr_trees[i], tr_states[i]
        rng = np.random.default_rng((args.seed * 1000003 + DS.epoch) * 100003 + i)
        S, G, M, A, T, W, D = [], [], [], [], [], [], []
        for _ in range(args.goals):
            goal = sample_goal(tr.f0, scales, rng, keep_h=float(rng.choice([1.0, 2.0, 3.0])), win=float(rng.choice([1.0, 2.0, 3.0])))
            ok = goal.ok(tr.vals); ok[0] = False
            pot = goal.potential(tr.vals, scales)
            e1, kind = expert_step1(tr, ok, pot)
            w = 0.5 if kind == "none" else 1.0
            tgt = np.zeros(N_ACT, np.float32)
            for k in np.flatnonzero(e1): tgt[int(tr.t["t1_site"][k]) * N_FRAG + int(tr.t["t1_frag"][k])] += e1[k]
            S.append(st["x0"]); G.append(goal_feats(goal, tr.f0, tr.vals[0], scales, mu, sd, 0, bool(args.feedback)))
            M.append(legal_mask_step1(tr)); A.append(False); T.append(tgt); W.append(w); D.append(delta_target_step1(tr, scales))
            ks = {int(rng.choice(tr.n1, p=e1)), int(rng.integers(tr.n1))}
            for k in ks:
                sp, idx, p = expert_step2(tr, k, ok, pot)
                t2 = np.zeros(N_ACT, np.float32); t2[STOP] = sp
                for ix, pp in zip(idx, p): t2[int(tr.t["t2_site"][ix]) * N_FRAG + int(tr.t["t2_frag"][ix])] += pp
                if t2.sum() < 0.5: continue
                S.append(st["d1"][k]); G.append(goal_feats(goal, tr.f0, tr.vals[tr.t["t1_node"][k]], scales, mu, sd, 1, bool(args.feedback)))
                M.append(legal_mask_step2(tr, k)); A.append(True); T.append(t2); W.append(w * (1.0 if kind != "none" else 0.5)); D.append(delta_target_step2(tr, k, scales))
        return S, G, M, A, T, W, D


def collate(batch):
    S = [s for b in batch for s in b[0]]
    cat = lambda j: [x for b in batch for x in b[j]]
    return (collate_states(S), torch.from_numpy(np.stack(cat(1))), torch.from_numpy(np.stack(cat(2))),
            torch.tensor(cat(3)), torch.from_numpy(np.stack(cat(4))), torch.tensor(cat(5), dtype=torch.float32), torch.from_numpy(np.stack(cat(6))))


dl = torch.utils.data.DataLoader(DS(), batch_size=max(1, args.bs // (args.goals * 3)), shuffle=True, drop_last=True,
                                 num_workers=args.workers, collate_fn=collate, persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None)
net = Policy(args.d, args.layers).to(dev)
print("params", sum(p.numel() for p in net.parameters()) / 1e6, "M", flush=True)
opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
total = args.epochs * len(dl)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + np.cos(np.pi * min(1, s / total))))

# fixed validation tasks (val parents, parent-relative goals, same generator)
vrng = np.random.default_rng(123)
val_tasks = []
for i, tr in enumerate(va_trees):
    for _ in range(max(1, args.val_tasks // len(va_trees))):
        val_tasks.append((tr, sample_goal(tr.f0, scales, vrng), i))
val_tasks = val_tasks[:args.val_tasks]


def to_dev(b): return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}


best, step, t0 = -1, 0, time.time()
for ep in range(args.epochs):
    DS.epoch = ep; net.train(); tl = 0; tn = 0
    for b, gf, mask, allow, tgt, w, dtg in dl:
        with torch.autocast(device_type="cuda" if dev == "cuda" else "cpu", dtype=torch.bfloat16):
            lg, dp = net(to_dev(b), gf.to(dev), aux=True)
        lg = masked_logits(lg.float(), mask.to(dev), allow.to(dev))
        loss = (-(tgt.to(dev) * torch.log_softmax(lg, -1)).sum(-1) * w.to(dev)).sum() / w.sum().to(dev)
        dtg = dtg.to(dev); fin = torch.isfinite(dtg)
        aux = F.smooth_l1_loss(dp.float()[fin], dtg[fin]) if fin.any() else loss * 0
        loss = loss + args.aux * aux
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); step += 1
        tl += loss.item(); tn += 1
        if step % 100 == 0: print(f"ep {ep} step {step}/{total} loss {tl/tn:.4f} {time.time()-t0:.0f}s", flush=True)
    q = rollout_queries(net, val_tasks, va_states, scales, mu, sd, feedback=bool(args.feedback), n_roll=24, dev=dev)
    sa = success_at(q, [1, 2, 5, 10, 20, 50])
    print(f"== epoch {ep} train loss {tl/max(tn,1):.4f} | val success@[1,2,5,10,20,50] = {np.round(sa,3)}", flush=True)
    score = sa[3]
    if score > best:
        best = score
        torch.save(dict(state=net.state_dict(), d=args.d, layers=args.layers, scales=scales, mu=mu, sd=sd, feedback=args.feedback, args=vars(args), val=sa), args.out)
        print("saved", flush=True)
