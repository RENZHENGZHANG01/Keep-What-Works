"""Merge preprocessed chunks, dedupe by canonical SMILES, assign group-based folds."""
import glob, sys, os, zlib, collections
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.chem import PROPS
from kww.paths import DATA

files = sorted(glob.glob(f"{DATA}/pre/*.parquet"))
tb = pa.concat_tables([pq.read_table(f) for f in files])
print("rows", tb.num_rows)
d = {c: tb.column(c).to_numpy(zero_copy_only=False) for c in tb.column_names}
canon = d["canon"]
ok = np.array([len(s) > 0 for s in canon])
print("unparsable", (~ok).sum())
# dedupe on canonical string (first occurrence)
seen, keep = set(), np.zeros(len(canon), bool)
for i, s in enumerate(canon):
    if ok[i] and s not in seen:
        seen.add(s); keep[i] = True
print("after dedupe", keep.sum())
d = {k: v[keep] for k, v in d.items()}
valid = d["valid"].astype(bool)
print("valid(editable-domain) rows", valid.sum(), " with >=1 site", (d["n_sites"] > 0).sum())
cnt = collections.Counter(d["gcore"][valid])
tot = valid.sum()
print("generic groups", len(cnt), "top10", [(k, v) for k, v in cnt.most_common(10)])
giant = {k for k, v in cnt.items() if v > 0.002 * tot}  # >0.2% of valid rows -> split by exact core
print("giant groups split by exact core:", len(giant), "covering", sum(cnt[k] for k in giant) / tot)
fold = np.array(["train"] * len(canon[keep]), dtype=object)
for i in np.where(valid)[0]:
    g = d["gcore"][i]
    key = d["core"][i] if g in giant else g  # giant generic groups are split by exact protected core
    h = zlib.crc32(key.encode()) % 100
    fold[i] = "test" if h >= 90 else ("val" if h >= 80 else "train")
d["fold"] = fold
for f in ["train", "val", "test"]:
    m = fold == f
    print(f, m.sum(), "valid", (m & valid).sum(), "with sites", (m & (d["n_sites"] > 0)).sum(),
          "groups", len(set(d["gcore"][m & valid])), "cores", len(set(d["core"][m & valid])))
cols = {k: pa.array(v) for k, v in d.items() if k != "valid"}
cols["valid"] = pa.array(valid)
pq.write_table(pa.table(cols), f"{DATA}/rows.parquet", compression="zstd")
print("stats for z-scoring (train rows):")
tr = fold == "train"
for p in PROPS:
    a = d[p][tr]; print(p, float(np.nanmean(a)), float(np.nanstd(a)), "nan", int(np.isnan(a).sum()))
