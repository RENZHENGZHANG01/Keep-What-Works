"""Attach TF-oracle values (all ten properties, float16) to every node of every tree shard of a split (GPU).
usage: label_trees.py SPLIT CKPT TAG [--stride i/n] [--pattern GLOB] [--workers 14]   -> DATA/values_TAG/<shard>.npy; finished shards are skipped, so stride arrays are restartable"""
import argparse, sys, os, glob, pickle, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import DATA
from kww.oracle import Oracle

ap = argparse.ArgumentParser()
ap.add_argument("split"); ap.add_argument("ckpt"); ap.add_argument("tag")
ap.add_argument("--stride", default="0/1"); ap.add_argument("--pattern", default="*"); ap.add_argument("--workers", type=int, default=14)
args = ap.parse_args()
STRIDE = [int(x) for x in args.stride.split("/")]
DEV, BATCH = "cuda", 2048
orc = Oracle(args.ckpt, device=DEV)


class DS(torch.utils.data.Dataset):
    def __init__(self, smiles): self.s = smiles
    def __len__(self): return len(self.s)
    def __getitem__(self, i): return orc.vocab.encode(self.s[i], orc.max_len)


def collate(b):
    L = max(map(len, b)); ids = torch.zeros(len(b), L, dtype=torch.long)
    for k, q in enumerate(b): ids[k, :len(q)] = torch.tensor(q)
    return ids


@torch.no_grad()
def predict(smiles):
    dl = torch.utils.data.DataLoader(DS(smiles), batch_size=BATCH, shuffle=False, num_workers=args.workers, collate_fn=collate, prefetch_factor=4)
    out = []
    for ids in dl:
        with torch.autocast(DEV, dtype=torch.bfloat16):
            out.append(orc.net(ids.to(DEV, non_blocking=True)).float().cpu().numpy())
    return np.concatenate(out) * orc.std + orc.mean


os.makedirs(f"{DATA}/values_{args.tag}", exist_ok=True)
t0 = time.time(); n = 0
for fi, f in enumerate(sorted(glob.glob(f"{DATA}/trees/{args.split}_{args.pattern}.pkl"))):
    if fi % STRIDE[1] != STRIDE[0]: continue
    out = f"{DATA}/values_{args.tag}/{os.path.basename(f)[:-4]}.npy"
    if os.path.exists(out): continue
    trees = pickle.load(open(f, "rb"))
    allsm = [s for t in trees for s in t["smiles"]]
    vals = predict(allsm).astype(np.float16)
    np.save(out + ".tmp.npy", vals); os.replace(out + ".tmp.npy", out)
    n += len(allsm)
    print(f"{os.path.basename(f)}: {len(allsm)} structures, total {n}, {n/(time.time()-t0):.0f}/s", flush=True)
