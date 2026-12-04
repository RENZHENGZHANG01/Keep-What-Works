"""Supervised learning of the language editor: LoRA on Qwen3-1.7B with the site/fragment heads, expert distribution e* on the two-edit trees.
usage: torchrun --standalone --nproc_per_node=4 train/train_sft_qwen.py --seed S   (4 GPUs, 432 samples per step, 44,000 steps; checkpoint <ckpt dir>/qwen_sft_s<seed>.pt)"""
import argparse, os, sys, time, random
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import CKPT, QWEN_DIR
from kww.tasks import load_split, get_scales, sample_goal
from kww.policy import (N_ACT, N_FRAG, STOP, goal_feats, expert_step1, expert_step2, legal_mask_step1, legal_mask_step2, masked_logits)
from kww.qwenpolicy import QwenPolicy, TextStates, build_text, tagged_smiles
from kww.evalpol import rollout_queries, success_at

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=QWEN_DIR); ap.add_argument("--tag", default="pb"); ap.add_argument("--out", default=None)   # default: <ckpt dir>/qwen_sft_s<seed>.pt
ap.add_argument("--feedback", type=int, default=1); ap.add_argument("--steps", type=int, default=44000); ap.add_argument("--goals", type=int, default=6)
ap.add_argument("--bs_parents", type=int, default=6); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--head_lr", type=float, default=1e-3)
ap.add_argument("--lora_r", type=int, default=32); ap.add_argument("--workers", type=int, default=6); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max_parents", type=int, default=0); ap.add_argument("--val_tasks", type=int, default=600); ap.add_argument("--eval_every", type=int, default=4000)
ap.add_argument("--device", default="cuda"); ap.add_argument("--no_gc", action="store_true")
args = ap.parse_args()
args.out = args.out or f"{CKPT}/qwen_sft_s{args.seed}.pt"
os.makedirs(os.path.dirname(args.out), exist_ok=True)
import torch.distributed as dist
WORLD = int(os.environ.get("WORLD_SIZE", 1)); RANK = int(os.environ.get("RANK", 0)); LOCAL = int(os.environ.get("LOCAL_RANK", 0))
if WORLD > 1:
    dist.init_process_group("nccl" if args.device == "cuda" else "gloo")
    if args.device == "cuda": torch.cuda.set_device(LOCAL)
dev = f"cuda:{LOCAL}" if (args.device == "cuda" and WORLD > 1) else args.device
torch.manual_seed(args.seed); np.random.seed(args.seed + RANK); random.seed(args.seed + RANK)   # same init on all ranks; different data streams
tr_trees = load_split("train", args.tag, args.max_parents or None); va_trees = load_split("val", args.tag)
scales, mu, sd = get_scales(args.tag)
print(f"train parents {len(tr_trees)} val {len(va_trees)}", flush=True)


class DS(torch.utils.data.Dataset):
    epoch = 0
    def __len__(self): return len(tr_trees)
    def __getitem__(self, i):
        tr = tr_trees[i]; t = tr.t
        rng = np.random.default_rng(((args.seed * 1000003 + DS.epoch) * 100003 + i) * 8 + RANK)
        x0 = tagged_smiles(t["root_mapped"], t["site_ids"], ()); d1c = {}
        def d1(k):
            if k not in d1c: d1c[k] = tagged_smiles(t["d1_mapped"][k], t["site_ids"], (t["site_ids"][int(t["t1_site"][k])],))
            return d1c[k]
        S, T, W, M, A = [], [], [], [], []
        for _ in range(args.goals):
            goal = sample_goal(tr.f0, scales, rng, keep_h=float(rng.choice([1.0, 2.0, 3.0])), win=float(rng.choice([1.0, 2.0, 3.0])))
            ok = goal.ok(tr.vals); ok[0] = False; pot = goal.potential(tr.vals, scales)
            e1, kind = expert_step1(tr, ok, pot); w = 0.5 if kind == "none" else 1.0
            tgt = np.zeros(N_ACT, np.float32)
            for k in np.flatnonzero(e1): tgt[int(t["t1_site"][k]) * N_FRAG + int(t["t1_frag"][k])] += e1[k]
            S.append(build_text(x0, goal_feats(goal, tr.f0, tr.vals[0], scales, mu, sd, 0, bool(args.feedback)), 0)); T.append(tgt); W.append(w)
            M.append(legal_mask_step1(tr)); A.append(False)
            for k in {int(rng.choice(tr.n1, p=e1)), int(rng.integers(tr.n1))}:
                sp, idx, p = expert_step2(tr, k, ok, pot)
                t2 = np.zeros(N_ACT, np.float32); t2[STOP] = sp
                for ix, pp in zip(idx, p): t2[int(t["t2_site"][ix]) * N_FRAG + int(t["t2_frag"][ix])] += pp
                if t2.sum() < 0.5: continue
                gf = goal_feats(goal, tr.f0, tr.vals[t["t1_node"][k]], scales, mu, sd, 1, bool(args.feedback))
                S.append(build_text(d1(k), gf, 1)); T.append(t2); W.append(w * (1.0 if kind != "none" else 0.5)); M.append(legal_mask_step2(tr, k)); A.append(True)
        return S, T, W, M, A


def collate(b):
    c = lambda j: [x for r in b for x in r[j]]
    return c(0), torch.from_numpy(np.stack(c(1))), torch.tensor(c(2), dtype=torch.float32), torch.from_numpy(np.stack(c(3))), torch.tensor(c(4))


dl = torch.utils.data.DataLoader(DS(), batch_size=args.bs_parents, shuffle=True, drop_last=True, num_workers=args.workers, collate_fn=collate, persistent_workers=True, prefetch_factor=4)
net = QwenPolicy(args.model, lora_r=args.lora_r, lora_alpha=2 * args.lora_r, dev=dev, grad_ckpt=not args.no_gc)
heads = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith(("site_head", "site_emb", "frag_head"))]
lora = [p for n, p in net.named_parameters() if p.requires_grad and "lora_" in n]
print(f"trainable: lora {sum(p.numel() for p in lora)/1e6:.1f}M heads {sum(p.numel() for p in heads)/1e6:.1f}M", flush=True)
if WORLD > 1:
    for p in [p for p in net.parameters() if p.requires_grad]: dist.broadcast(p.data, 0)
opt = torch.optim.AdamW([dict(params=lora, lr=args.lr), dict(params=heads, lr=args.head_lr)], weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 150) * 0.5 * (1 + np.cos(np.pi * min(1, s / args.steps))))
vrng = np.random.default_rng(123); val_tasks = []
for i, tr in enumerate(va_trees):
    for _ in range(max(1, args.val_tasks // len(va_trees))): val_tasks.append((tr, sample_goal(tr.f0, scales, vrng), i))
val_tasks = val_tasks[:args.val_tasks]; va_states = TextStates(va_trees)
AC = dict(device_type="cuda" if dev == "cuda" else "cpu", dtype=torch.bfloat16)
best, step, t0, tl, tn, ep = -1, 0, time.time(), 0.0, 0, 0
while step < args.steps:
    DS.epoch = ep; ep += 1
    for texts, tgt, w, mask, allow in dl:
        net.train()
        with torch.autocast(**AC): raw = net.raw_logits(texts)
        lg = masked_logits(raw.float(), mask.to(dev), allow.to(dev))
        loss = (-(tgt.to(dev) * torch.log_softmax(lg, -1)).sum(-1) * w.to(dev)).sum() / w.sum().to(dev)
        opt.zero_grad(set_to_none=True); loss.backward()
        if WORLD > 1:
            for g in opt.param_groups:
                for p in g["params"]:
                    if p.grad is not None: dist.all_reduce(p.grad); p.grad /= WORLD
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0); opt.step(); sched.step(); step += 1
        tl += loss.item(); tn += 1
        if step % 50 == 0 and RANK == 0: print(f"step {step}/{args.steps} samples {step*args.bs_parents*WORLD*18/1e6:.2f}M loss {tl/tn:.4f} {time.time()-t0:.0f}s", flush=True)
        if step % 50 == 0: tl = tn = 0
        if step % args.eval_every == 0 or step == args.steps:
            if RANK == 0:
                net.eval(); q = rollout_queries(net, val_tasks, va_states, scales, mu, sd, feedback=bool(args.feedback), n_roll=12, dev=dev)
                sa = success_at(q, [1, 2, 5, 10, 20, 50]); print(f"== step {step} samples {step*args.bs_parents*WORLD*18/1e6:.2f}M val success@[1,2,5,10,20,50] = {np.round(sa,3)}", flush=True)
                if sa[3] > best:
                    best = sa[3]; torch.save(dict(kind="qwen", path=args.model, lora_r=args.lora_r, lora_alpha=2 * args.lora_r, trainable=net.trainable_state(), scales=scales, mu=mu, sd=sd,
                                                  feedback=args.feedback, args=vars(args), val=sa, samples_M=step * args.bs_parents * WORLD * 18 / 1e6), args.out); print("saved", flush=True)
            if WORLD > 1: dist.barrier()
        if step >= args.steps: break
