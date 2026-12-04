"""Fused-ring parents: rows that are not editable under the strict ring policy but are under protect_system, drawn with the site-count quotas of select_parents.py.
usage (KWW_SETTING=fused KWW_RUN_DIR=<root>/fused): select_parents_fused.py SPLIT(test_f|val_f|train_f) N CAP [MAX_HEAVY=60]"""
import sys, os, random, collections
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import DATA, DATA_ROOT

split, N, CAP = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
MAXH = int(sys.argv[4]) if len(sys.argv) > 4 else 60
fold = split.split("_")[0]
QUOTA = {1: .05, 2: .15, 3: .20, 4: .20, 5: .15, 6: .10, 7: .075, 8: .075}
t = pq.read_table(f"{DATA}/rows.parquet", columns=["gid", "canon", "fold", "valid", "n_sites", "nheavy", "gcore"]).to_pydict()
ov = pq.read_table(f"{DATA_ROOT}/lib19/data/rows.parquet", columns=["canon", "valid"]).to_pydict()
main_domain = {c for c, v in zip(ov["canon"], ov["valid"]) if v}
rng = random.Random(4242 + len(split))
by = collections.defaultdict(list); heavy = []
for i in range(len(t["canon"])):
    if t["fold"][i] == fold and t["valid"][i] and t["canon"][i] not in main_domain and 1 <= t["n_sites"][i] <= 8:
        heavy.append(t["nheavy"][i])
        if t["nheavy"][i] <= MAXH:
            by[t["n_sites"][i]].append(i)
print(split, "candidates", len(heavy), "heavy atoms percentiles 25/50/75/90:", np.percentile(heavy, [25, 50, 75, 90]), "kept (<= %d):" % MAXH, sum(len(v) for v in by.values()))
chosen = []
for k, q in QUOTA.items():
    rows = by[k]; rng.shuffle(rows); used = collections.Counter(); got = []
    for i in rows:
        if used[t["gcore"][i]] < CAP:
            used[t["gcore"][i]] += 1; got.append(i)
        if len(got) >= int(N * q):
            break
    print(" sites", k, "want", int(N * q), "got", len(got)); chosen += got
rng.shuffle(chosen)
cols = {c: [t[c][i] for i in chosen] for c in ["gid", "canon", "fold", "n_sites", "nheavy", "gcore"]}; cols["row"] = chosen
pq.write_table(pa.table(cols), f"{DATA}/parents_{split}.parquet")
print(split, "total", len(chosen), "families", len(set(cols["gcore"])))
