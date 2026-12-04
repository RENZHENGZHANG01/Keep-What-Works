"""Embed every row (canonical string, '[*]' form) with frozen polyBERT -> fp16 array [N, 600] at <root>/shared/polybert/emb_rows_f16.npy. usage: pb_embed.py   (GPU)"""
import sys, os, time
import numpy as np, torch, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import DATA, POLYBERT_DIR
from kww.pbcommon import load_pb, to_pb
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
canon = pq.read_table(f"{DATA}/rows.parquet", columns=["canon"]).column("canon").to_pylist()
N = len(canon); lens = np.array([len(s) for s in canon]); order = np.argsort(lens, kind="stable")
order = order[lens[order] > 0]
os.makedirs(POLYBERT_DIR, exist_ok=True)
out = f"{POLYBERT_DIR}/emb_rows_f16.npy"
E = np.lib.format.open_memmap(out, mode="w+", dtype=np.float16, shape=(N, 600)); E[:] = 0
tok, model = load_pb("cuda")
BS = 1024
batches = [order[i:i + BS] for i in range(0, len(order), BS)]


class DS(torch.utils.data.Dataset):
    def __len__(self): return len(batches)
    def __getitem__(self, i):
        idx = batches[i]
        enc = tok([to_pb(canon[j]) for j in idx], padding=True, truncation=True, max_length=512, return_tensors="pt")
        return idx, enc["input_ids"], enc["attention_mask"]


dl = torch.utils.data.DataLoader(DS(), batch_size=None, shuffle=False, num_workers=8, prefetch_factor=6)
t0 = time.time(); n = 0
with torch.no_grad():
    for k, (idx, ids, am) in enumerate(dl):
        ids, am = ids.cuda(non_blocking=True), am.cuda(non_blocking=True)
        h = model(input_ids=ids, attention_mask=am).last_hidden_state.float()
        m = am.unsqueeze(-1).to(h.dtype)
        E[idx] = ((h * m).sum(1) / m.sum(1).clamp(min=1e-9)).cpu().numpy().astype(np.float16)
        n += len(idx)
        if k % 200 == 0: print(f"{n}/{len(order)} {n/(time.time()-t0):.0f}/s", flush=True)
E.flush()
print("done", out, N, "nonempty", len(order), f"{len(order)/(time.time()-t0):.0f}/s", flush=True)
