"""Rows of the fused-ring domain: fused/bridged ring systems are protected as a whole (KWW_SETTING=fused, KWW_RUN_DIR=<root>/fused).
Rows that are editable in the main domain keep their fold. Newly editable rows inherit the fold of a main-domain row with the same exact protected core,
else the fold of their generic core family (crc32 rule for the giant families), so families never cross folds.
usage: make_split_fused.py   (reads DATA/pre/*.parquet and <root>/lib19/data/rows.parquet, writes DATA/rows.parquet)"""
import glob, sys, os, zlib, collections
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import DATA, DATA_ROOT

tb = pa.concat_tables([pq.read_table(f) for f in sorted(glob.glob(f"{DATA}/pre/*.parquet"))])
d = {c: tb.column(c).to_numpy(zero_copy_only=False) for c in tb.column_names}
old = pq.read_table(f"{DATA_ROOT}/lib19/data/rows.parquet", columns=["canon", "fold", "valid", "core", "gcore"]).to_pydict()
seen, keep = set(), np.zeros(len(d["canon"]), bool)
for i, s in enumerate(d["canon"]):
    if len(s) and s not in seen:
        seen.add(s); keep[i] = True
d = {k: v[keep] for k, v in d.items()}
valid = d["valid"].astype(bool)
print("rows", len(d["canon"]), "valid", int(valid.sum()), "with a site", int((valid & (d["n_sites"] > 0)).sum()))

old_fold, old_valid = dict(zip(old["canon"], old["fold"])), dict(zip(old["canon"], old["valid"]))
core_fold, family_size = {}, collections.Counter()
for fold, v, core, gcore in zip(old["fold"], old["valid"], old["core"], old["gcore"]):
    if v:
        core_fold[core] = fold; family_size[gcore] += 1
giant = {g for g, n in family_size.items() if n > 0.002 * sum(family_size.values())}

fold = np.array(["train"] * len(d["canon"]), dtype=object)
for i, s in enumerate(d["canon"]):
    if s in old_fold:
        fold[i] = old_fold[s]
newly = 0
for i in np.where(valid)[0]:
    if old_valid.get(d["canon"][i], False):
        continue
    core, gcore = d["core"][i], d["gcore"][i]
    if core in core_fold:
        fold[i] = core_fold[core]
    else:
        h = zlib.crc32((core if gcore in giant else gcore).encode()) % 100
        fold[i] = "test" if h >= 90 else ("val" if h >= 80 else "train")
    newly += 1
print("newly editable rows", newly)
for f in ["train", "val", "test"]:
    m = fold == f
    print(f, int(m.sum()), "valid", int((m & valid).sum()), "with sites", int((m & (d["n_sites"] > 0)).sum()), "cores", len(set(d["core"][m & valid])))
folds_of_core = collections.defaultdict(set)
for core, f in zip(d["core"][valid], fold[valid]):
    folds_of_core[core].add(f)
print("exact cores in more than one fold:", sum(1 for s in folds_of_core.values() if len(s) > 1))
d["fold"] = fold
cols = {k: pa.array(v) for k, v in d.items() if k != "valid"}
cols["valid"] = pa.array(valid)
pq.write_table(pa.table(cols), f"{DATA}/rows.parquet", compression="zstd")
