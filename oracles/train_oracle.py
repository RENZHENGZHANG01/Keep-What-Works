"""Train a SMILES-transformer oracle on the train-fold rows of polyOne (all ten properties); keep the best epoch on val-fold rows (GPU, resumable).
TF-A (partner oracle): --epochs 80 --seed 3;  TF-B (audit oracle): --epochs 80 --seed 7;  both with --lr 5e-4 --bs 512."""
import argparse, os, sys, time, copy, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.chem import PROPS
from kww.paths import DATA
from kww.oracle import Vocab, tokenize, random_smiles, TfOracle

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--bs", type=int, default=512)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--workers", type=int, default=12)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--d", type=int, default=0)
ap.add_argument("--layers", type=int, default=0)
ap.add_argument("--max_len", type=int, default=256)
ap.add_argument("--max_rows", type=int, default=0)
ap.add_argument("--rand_p", type=float, default=0.5)
ap.add_argument("--val_rows", type=int, default=60000)
ap.add_argument("--drop", type=float, default=0.0)
ap.add_argument("--wd", type=float, default=0.01)
ap.add_argument("--device", default="cuda")
args = ap.parse_args()
torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)

tb = pq.read_table(f"{DATA}/rows.parquet", columns=["canon", "fold"] + PROPS)
canon = np.array(tb.column("canon").to_pylist(), dtype=object)
fold = np.array(tb.column("fold").to_pylist(), dtype=object)
Y = np.stack([tb.column(p).to_numpy(zero_copy_only=False) for p in PROPS], 1).astype(np.float32)
tr = np.where(fold == "train")[0]
if args.max_rows: tr = tr[: args.max_rows]
va = np.where(fold == "val")[0]
rng = np.random.RandomState(0); va = rng.choice(va, min(len(va), args.val_rows), replace=False)
mean, std = Y[tr].mean(0), Y[tr].std(0)
Yz = (Y - mean) / std
print(f"train {len(tr)} val {len(va)} props {PROPS}", flush=True)

from collections import Counter
cnt = Counter()
for s in canon[rng.choice(tr, min(len(tr), 300000), replace=False)]:
    cnt.update(tokenize(s))
vocab = Vocab([t for t, c in cnt.most_common() if c >= 20])
print("vocab", len(vocab.itos), flush=True)


class DS(torch.utils.data.Dataset):
    def __init__(self, idx, train): self.idx, self.train = idx, train
    def __len__(self): return len(self.idx)
    def __getitem__(self, i):
        j = self.idx[i]; s = canon[j]
        if self.train and random.random() < args.rand_p: s = random_smiles(s)
        return vocab.encode(s, args.max_len), Yz[j]


def collate(batch):
    ys = torch.from_numpy(np.stack([b[1] for b in batch]))
    L = max(len(b[0]) for b in batch)
    ids = torch.zeros(len(batch), L, dtype=torch.long)
    for k, b in enumerate(batch): ids[k, :len(b[0])] = torch.tensor(b[0])
    return (ids,), ys


def loader(idx, train):
    return torch.utils.data.DataLoader(DS(idx, train), batch_size=args.bs, shuffle=train, drop_last=train,
                                       num_workers=args.workers, collate_fn=collate, persistent_workers=True,
                                       prefetch_factor=6, pin_memory=(args.device == "cuda"))


dev = args.device
AC = dict(device_type="cuda" if dev == "cuda" else "cpu", dtype=torch.bfloat16)
cfg = dict(d=args.d or 512, layers=args.layers or 10, heads=8, max_len=args.max_len)
net = TfOracle(len(vocab.itos), len(PROPS), drop=args.drop, **cfg)
net.to(dev)
print("params", sum(p.numel() for p in net.parameters()) / 1e6, "M", flush=True)
ema = copy.deepcopy(net).eval()
for p in ema.parameters(): p.requires_grad_(False)
opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
tl, vl = loader(tr, True), loader(va, False)
total = args.epochs * len(tl); warm = 1000
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1, s / total))))


def fwd(model, inp):
    inp = [t.to(dev, non_blocking=True) if torch.is_tensor(t) else t for t in inp]
    return model(*inp)


@torch.no_grad()
def evaluate(model):
    model.eval(); P = []; T = []
    for inp, y in vl:
        with torch.autocast(**AC):
            P.append(fwd(model, inp).float().cpu().numpy())
        T.append(y.numpy())
    P, T = np.concatenate(P) * std + mean, np.concatenate(T) * std + mean
    mae = np.abs(P - T).mean(0); r2 = 1 - ((P - T) ** 2).sum(0) / ((T - T.mean(0)) ** 2).sum(0)
    return mae, r2


best, step, t0, start_ep = 1e9, 0, time.time(), 0
last = args.out + ".last"
if os.path.exists(last):
    ck = torch.load(last, map_location="cpu", weights_only=False)
    net.load_state_dict(ck["net"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
    best, step, start_ep = ck["best"], ck["step"], ck["ep"] + 1
    print("resumed from epoch", ck["ep"], flush=True)
for ep in range(start_ep, args.epochs):
    net.train()
    for inp, y in tl:
        with torch.autocast(**AC):
            pred = fwd(net, inp)
        loss = F.huber_loss(pred.float(), y.to(dev), delta=1.0)
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step(); step += 1
        dec = min(0.999, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, pn in zip(ema.parameters(), net.parameters()): pe.mul_(dec).add_(pn.detach(), alpha=1 - dec)
        if step % 200 == 0:
            print(f"ep {ep} step {step}/{total} loss {loss.item():.4f} lr {sched.get_last_lr()[0]:.2e} {time.time()-t0:.0f}s", flush=True)
    mae, r2 = evaluate(ema)
    score = float((mae / std).mean())
    print(f"== epoch {ep} val nMAE {score:.4f} | " + " ".join(f"{p}:{m:.3g}/{r:.3f}" for p, m, r in zip(PROPS, mae, r2)), flush=True)
    if score < best:
        best = score
        torch.save(dict(arch="tf", props=PROPS, mean=mean, std=std, cfg=cfg, state=ema.state_dict(), vocab=vocab.itos, val_nmae=score, epoch=ep, args=vars(args)), args.out)
        print("saved", args.out, flush=True)
    torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), best=best, step=step, ep=ep), last + ".tmp")
    os.replace(last + ".tmp", last)
