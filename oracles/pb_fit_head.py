"""MLP head on frozen polyBERT fingerprints of the train-fold rows (validation sample: 60,000 val-fold rows). usage: pb_fit_head.py SEED [steps=250000]   (GPU; the oracle PB3 averages seeds 0, 1, 2)"""
import sys, os, math, time, copy
import numpy as np, torch, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.chem import PROPS
from kww.paths import DATA
from kww.paths import POLYBERT_DIR
from kww.oracle import PbHead
seed = int(sys.argv[1]); steps = int(sys.argv[2]) if len(sys.argv) > 2 else 250000
BS, LR, HID, LAY = 4096, 1e-3, 2048, 3
dev = "cuda"; torch.manual_seed(seed); np.random.seed(seed)
tb = pq.read_table(f"{DATA}/rows.parquet", columns=["canon", "fold"] + PROPS)
canon = tb.column("canon").to_pylist(); fold = np.array(tb.column("fold").to_pylist(), dtype=object)
Y = np.stack([tb.column(p).to_numpy(zero_copy_only=False) for p in PROPS], 1).astype(np.float32)
nonempty = np.array([len(s) > 0 for s in canon])
tr = np.where((fold == "train") & nonempty)[0]
va = np.where((fold == "val") & nonempty)[0]
rng = np.random.RandomState(0); va = rng.choice(np.where(fold == "val")[0], 60000, replace=False); va = va[nonempty[va]]
mean, std = Y[np.where(fold == "train")[0]].mean(0), Y[np.where(fold == "train")[0]].std(0)
print(f"train {len(tr)} val {len(va)} seed {seed}", flush=True)
Em = np.load(f"{POLYBERT_DIR}/emb_rows_f16.npy", mmap_mode="r")
X = torch.empty(len(Em), 600, dtype=torch.float16, device=dev)
for i in range(0, len(Em), 500_000): X[i:i + 500_000] = torch.from_numpy(np.ascontiguousarray(Em[i:i + 500_000])).to(dev)
trt = torch.from_numpy(tr).to(dev); vat = torch.from_numpy(va).to(dev)
mu = torch.zeros(600, device=dev); sq = torch.zeros(600, device=dev)
for i in range(0, len(tr), 500_000):
    c = X[trt[i:i + 500_000]].float(); mu += c.sum(0); sq += (c * c).sum(0)
mu /= len(tr); sd = (sq / len(tr) - mu * mu).clamp(min=1e-12).sqrt() + 1e-6
Yz = torch.from_numpy((Y - mean) / std).to(dev)
W = torch.ones(len(PROPS), device=dev); W[:3] = 3.0
net = PbHead(len(PROPS), HID, LAY).to(dev); ema = copy.deepcopy(net).eval()
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.01, betas=(0.9, 0.99))
g = torch.Generator(device=dev); g.manual_seed(seed); best = (1e9, None, None); t0 = time.time(); warm = 1000
for step in range(steps):
    lr = LR * min(1, (step + 1) / warm) * (0.5 * (1 + math.cos(math.pi * step / steps)) * 0.98 + 0.02)
    for pg in opt.param_groups: pg["lr"] = lr
    idx = trt[torch.randint(0, len(trt), (BS,), device=dev, generator=g)]
    xb = (X[idx].float() - mu) / sd
    with torch.autocast("cuda", dtype=torch.bfloat16): out = net(xb)
    loss = (torch.nn.functional.huber_loss(out.float(), Yz[idx], delta=0.2, reduction="none") * W).mean()
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    with torch.no_grad():
        dd = min(0.999, (1 + step) / (10 + step))
        for pe, pm in zip(ema.parameters(), net.parameters()): pe.lerp_(pm, 1 - dd)
    if (step + 1) % 10000 == 0 or step + 1 == steps:
        with torch.no_grad(): pv = ema((X[vat].float() - mu) / sd).float().cpu().numpy() * std + mean
        mae = np.abs(pv - Y[va]).mean(0); score = float(np.mean(mae[:3] / std[:3]))
        if score < best[0]: best = (score, mae.copy(), copy.deepcopy(ema.state_dict()))
        print(step + 1, f"loss {loss.item():.4f} Tg {mae[0]:.3f} Egc {mae[1]:.4f} Eea {mae[2]:.4f} t {time.time()-t0:.0f}s", flush=True)
HEADS = f"{POLYBERT_DIR}/heads"
os.makedirs(HEADS, exist_ok=True)
torch.save(dict(state=best[2], mu=mu.cpu(), sd=sd.cpu(), mean=mean, std=std, hidden=HID, layers=LAY, props=PROPS, val_mae=best[1].tolist()), f"{HEADS}/head_s{seed}.pt")
print("DONE best main3 nMAE", best[0], "Tg", best[1][0], "Egc", best[1][1], "Eea", best[1][2], flush=True)
