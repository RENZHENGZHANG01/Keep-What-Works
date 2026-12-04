"""Attach polyBERT-head oracle values (all 10 props, float16) to every node of every tree shard of a split. usage: label_trees_pb.py SPLIT CKPT TAG [--stride i/n]   -> DATA/values_TAG/<shard>.npy (GPU; finished shards are skipped)"""
import argparse, sys, os, glob, pickle, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import DATA
from kww.oracle import load_oracle
from kww.pbcommon import to_pb
ap = argparse.ArgumentParser()
ap.add_argument("split"); ap.add_argument("ckpt"); ap.add_argument("tag"); ap.add_argument("--stride", default="0/1")
args = ap.parse_args()
split, ckpt, tag = args.split, args.ckpt, args.tag
STRIDE = [int(x) for x in args.stride.split("/")]
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
orc = load_oracle(ckpt, "cuda"); assert orc.arch == "pb"
BS = 1024


@torch.no_grad()
def predict(smiles):
    order = np.argsort([len(s) for s in smiles], kind="stable")
    batches = [order[i:i + BS] for i in range(0, len(order), BS)]

    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(batches)
        def __getitem__(self, i):
            e = orc.tok([to_pb(smiles[j]) for j in batches[i]], padding=True, truncation=True, max_length=512, return_tensors="pt")
            return batches[i], e["input_ids"], e["attention_mask"]
    dl = torch.utils.data.DataLoader(DS(), batch_size=None, shuffle=False, num_workers=8, prefetch_factor=6)
    out = np.zeros((len(smiles), len(orc.props)), np.float32)
    for idx, ids, am in dl:
        ids, am = ids.cuda(non_blocking=True), am.cuda(non_blocking=True)
        h = orc.enc(input_ids=ids, attention_mask=am).last_hidden_state.float()
        m = am.unsqueeze(-1).to(h.dtype)
        out[idx] = orc.predict_emb((h * m).sum(1) / m.sum(1).clamp(min=1e-9))
    return out


os.makedirs(f"{DATA}/values_{tag}", exist_ok=True)
t0 = time.time(); n = 0
for fi, f in enumerate(sorted(glob.glob(f"{DATA}/trees/{split}_*.pkl"))):
    if fi % STRIDE[1] != STRIDE[0]: continue
    out = f"{DATA}/values_{tag}/{os.path.basename(f)[:-4]}.npy"
    if os.path.exists(out): continue
    trees = pickle.load(open(f, "rb"))
    allsm = [s for t in trees for s in t["smiles"]]
    vals = predict(allsm).astype(np.float16)
    np.save(out + ".tmp.npy", vals); os.replace(out + ".tmp.npy", out)
    n += len(allsm)
    print(f"{os.path.basename(f)}: {len(allsm)} structures, total {n}, {n/(time.time()-t0):.0f}/s", flush=True)
