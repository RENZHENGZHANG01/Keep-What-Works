"""Canonicalise one chunk of a polyOne shard; write labels + editor-domain flags + family keys.
usage: preprocess_polyone.py SHARD(0-9) CHUNK NCHUNKS   (one array task per (shard, chunk); output DATA/pre/sXX_cYY.parquet)"""
import sys, time, os
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.chem import PROPS, SHARDS, canon_row
from kww.paths import DATA, RAW_DIR

shard, chunk, nchunks = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
tb = pq.ParquetFile(f"{RAW_DIR}/{SHARDS[shard]}.parquet").read(columns=["smiles"] + PROPS)
n = tb.num_rows
lo, hi = n * chunk // nchunks, n * (chunk + 1) // nchunks
smiles = tb.column("smiles").slice(lo, hi - lo).to_pylist()
props = {p: tb.column(p).slice(lo, hi - lo).to_numpy(zero_copy_only=False).astype(np.float32) for p in PROPS}
t = time.time()
rows = [canon_row(s) for s in smiles]
print(f"shard {shard} chunk {chunk}: {len(rows)} rows in {time.time()-t:.0f}s", flush=True)
cols = {"gid": pa.array(np.arange(lo, hi, dtype=np.int64) + shard * 10_000_000)}
for k, typ in [("canon", pa.string()), ("code", pa.string()), ("core", pa.string()), ("gcore", pa.string())]:
    cols[k] = pa.array([r[k] for r in rows], typ)
cols["valid"] = pa.array([r["valid"] for r in rows])
cols["n_sites"] = pa.array([r["n_sites"] for r in rows], pa.int16())
cols["nheavy"] = pa.array([r["nheavy"] for r in rows], pa.int16())
for p in PROPS: cols[p] = pa.array(props[p])
os.makedirs(f"{DATA}/pre", exist_ok=True)
pq.write_table(pa.table(cols), f"{DATA}/pre/s{shard:02d}_c{chunk:02d}.parquet", compression="zstd")
