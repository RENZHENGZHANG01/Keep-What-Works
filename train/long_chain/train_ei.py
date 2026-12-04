"""Expert-iteration training round: continue from the previous editor on  replay (two-edit expert loss, tabulated train trees)  +  lambda x chain steps
(aggregated rounds 1..r).  --arm c2 = placebo: replay only, identical steps/lr/schedule, no depth input.
usage: train_ei.py FAMILY SEED ROUND [--arm ei|c2] [--steps N]
in : round 1 -> supervised checkpoint; round r>1 -> deep/{arm}/{family}_s{seed}_r{r-1}.pt        out: deep/{arm}/{family}_s{seed}_r{r}.pt   (arm ei is stored under deep/ei)"""
import argparse, os, sys, time, glob, pickle, random
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from engine import *

ap = argparse.ArgumentParser()
ap.add_argument("family"); ap.add_argument("seed", type=int); ap.add_argument("round", type=int)
ap.add_argument("--arm", default="ei", choices=["ei", "c2"]); ap.add_argument("--steps", type=int, default=0)
ap.add_argument("--lam", type=float, default=1.0); ap.add_argument("--bs_ei", type=int, default=0)
ap.add_argument("--workers", type=int, default=10); ap.add_argument("--device", default="cuda")
args = ap.parse_args()
G = args.family == "graph"
STEPS = args.steps or (1500 if G else 800)
BS_EI = args.bs_ei or (256 if G else 64)
odir = f"{DEEP_ROOT}/{args.arm}"; os.makedirs(odir, exist_ok=True)
out = f"{odir}/{args.family}_s{args.seed}_r{args.round}.pt"
if os.path.exists(out):
    print("already done", out); sys.exit(0)
init = INIT[args.family][args.seed] if args.round == 1 else f"{odir}/{args.family}_s{args.seed}_r{args.round - 1}.pt"
import torch, torch.nn.functional as F
from kww.tasks import load_split, get_scales
from kww.policy import N_FRAG, MAX_SITES, masked_logits, collate_states
from replay import *
torch.manual_seed(args.seed * 10 + args.round); np.random.seed(args.seed * 10 + args.round); random.seed(args.seed * 10 + args.round)
dev = args.device
net, ck, is_text, _ = load_net(init, dev, grad_ckpt=True)
scales, mu, sd = get_scales("pb")
trees = load_split("train", "pb", pattern="0*", light=True)
print(f"{args.family} s{args.seed} r{args.round} arm {args.arm}: init {init}; {len(trees)} replay parents; steps {STEPS}", flush=True)

steps_ei = []
if args.arm == "ei":
    for r in range(1, args.round + 1):
        fs = sorted(glob.glob(f"{DEEP_ROOT}/ei/chains_{args.family}_s{args.seed}_r{r}_sh*of*.pkl"))
        assert fs, f"no chain files for round {r}"
        n_of = {int(f.rsplit("of", 1)[1].split(".")[0]) for f in fs}
        assert len(n_of) == 1 and len(fs) == n_of.pop(), f"incomplete shards for round {r}: {fs}"
        nch = 0
        for f in fs:
            d = pickle.load(open(f, "rb")); nch += len(d["chains"])
            for c in d["chains"]: steps_ei += c["steps"]
        print(f"round {r}: {len(fs)} shards, {nch} chains", flush=True)
    dep = np.array([s["depth"] for s in steps_ei])
    print(f"EI steps {len(steps_ei)}; depth hist 0/1/2/3/4+ = {[int((dep == k).sum()) for k in range(4)] + [int((dep >= 4).sum())]}", flush=True)

if G:
    tr_states = load_states("0*")
    ds = GraphReplay(trees, tr_states, scales, mu, sd, args.seed * 10 + args.round)
    dl = torch.utils.data.DataLoader(ds, batch_size=28, shuffle=True, drop_last=True, num_workers=args.workers, collate_fn=graph_replay_collate, persistent_workers=True, prefetch_factor=4)
    params = [dict(params=list(net.parameters()), lr=3e-4)]
else:
    ds = QwenReplay(trees, scales, mu, sd, args.seed * 10 + args.round)
    dl = torch.utils.data.DataLoader(ds, batch_size=6, shuffle=True, drop_last=True, num_workers=args.workers, collate_fn=qwen_replay_collate, persistent_workers=True, prefetch_factor=4)
    heads = [p for n, p in net.named_parameters() if p.requires_grad and n.startswith(("site_head", "site_emb", "frag_head"))]
    lora = [p for n, p in net.named_parameters() if p.requires_grad and "lora_" in n]
    params = [dict(params=lora, lr=5e-5), dict(params=heads, lr=3e-4)]
opt = torch.optim.AdamW(params, weight_decay=0.01 if G else 0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 50) * 0.5 * (1 + np.cos(np.pi * min(1, s / STEPS))))
AC = dict(device_type="cuda" if dev == "cuda" else "cpu", dtype=torch.bfloat16)
rng = np.random.default_rng(args.seed * 10 + args.round + 99)


def to_dev(b): return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}


def ei_batch():
    ix = rng.integers(len(steps_ei), size=BS_EI); b = [steps_ei[i] for i in ix]
    mask = np.zeros((BS_EI, MAX_SITES, N_FRAG), bool)
    for k, s in enumerate(b): mask[k, s["unused"], :] = True
    allow = np.array([s["depth"] >= 1 for s in b])
    act = np.array([s["act"] for s in b]); gf = np.stack([s["gf"] for s in b])
    return b, torch.from_numpy(gf), torch.from_numpy(mask), torch.from_numpy(allow), torch.from_numpy(act)


def graph_step(rb):
    b, gf, mask, allow, tgt, w, dtg = rb
    with torch.autocast(**AC):
        lg, dp = net(to_dev(b), gf.to(dev), aux=True)
    lg = masked_logits(lg.float(), mask.to(dev), allow.to(dev))
    l_rep = (-(tgt.to(dev) * torch.log_softmax(lg, -1)).sum(-1) * w.to(dev)).sum() / w.sum().to(dev)
    dtg = dtg.to(dev); fin = torch.isfinite(dtg)
    aux = F.smooth_l1_loss(dp.float()[fin], dtg[fin]) if fin.any() else l_rep * 0
    loss = l_rep + 0.5 * aux
    l_ei = torch.zeros((), device=dev)
    if args.arm == "ei":
        eb, egf, emask, eallow, eact = ei_batch()
        with torch.autocast(**AC):
            elg = net(to_dev(collate_states([s["st"] for s in eb])), egf.to(dev))
        elg = masked_logits(elg.float(), emask.to(dev), eallow.to(dev))
        l_ei = F.cross_entropy(elg, eact.to(dev))
        loss = loss + args.lam * l_ei
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return l_rep.item(), l_ei.item()


def qwen_step(rb):
    from kww.qwenpolicy import build_text
    texts, tgt, w, mask, allow = rb
    opt.zero_grad(set_to_none=True)
    with torch.autocast(**AC): raw = net.raw_logits(texts)
    lg = masked_logits(raw.float(), mask.to(dev), allow.to(dev))
    l_rep = (-(tgt.to(dev) * torch.log_softmax(lg, -1)).sum(-1) * w.to(dev)).sum() / w.sum().to(dev)
    l_rep.backward(); l_ei = torch.zeros(())
    if args.arm == "ei":
        eb, egf, emask, eallow, eact = ei_batch()
        et = [build_text(s["st"], s["gf"], min(s["depth"], 1)) for s in eb]
        with torch.autocast(**AC): eraw = net.raw_logits(et)
        elg = masked_logits(eraw.float(), emask.to(dev), eallow.to(dev))
        l_ei = F.cross_entropy(elg, eact.to(dev))
        (args.lam * l_ei).backward()
    torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0); opt.step()
    return l_rep.item(), float(l_ei)


net.train(); step, t0, tr_, te_, tn = 0, time.time(), 0.0, 0.0, 0
while step < STEPS:
    ds.__class__.epoch += 1
    for rb in dl:
        a, b = (graph_step if G else qwen_step)(rb); sched.step(); step += 1
        tr_ += a; te_ += b; tn += 1
        if step % 50 == 0:
            print(f"step {step}/{STEPS} replay {tr_ / tn:.4f} ei {te_ / tn:.4f} {time.time() - t0:.0f}s", flush=True); tr_ = te_ = 0.0; tn = 0
        if step >= STEPS: break
net.eval()
save_net(net, ck, out, is_text, deep=(args.arm == "ei"), ei_round=args.round, arm=args.arm)
print("saved", out, flush=True)
