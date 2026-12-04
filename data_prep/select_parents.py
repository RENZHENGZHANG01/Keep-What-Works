"""Stratified-by-#sites, group-capped parent selection for tree building (fixed seed; no label access)."""
import sys, os, random, collections
import pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import DATA

QUOTA = {1: .05, 2: .15, 3: .20, 4: .20, 5: .15, 6: .10, 7: .075, 8: .075}
PLAN = {"train": (30000, 10), "val": (2500, 3), "test": (5000, 3)}  # (n parents, cap per generic group)
t = pq.read_table(f"{DATA}/rows.parquet", columns=["gid", "canon", "fold", "valid", "n_sites", "nheavy", "gcore"]).to_pydict()
rng = random.Random(20261002)
for split, (n, cap) in PLAN.items():
    by_site = collections.defaultdict(list)
    for i in range(len(t["canon"])):
        if t["fold"][i] == split and t["valid"][i] and 1 <= t["n_sites"][i] <= 8 and t["nheavy"][i] <= 60:
            by_site[t["n_sites"][i]].append(i)
    chosen = []
    for k, q in QUOTA.items():
        rows = by_site[k]; rng.shuffle(rows)
        used = collections.Counter(); got = []
        for i in rows:
            g = t["gcore"][i]
            if used[g] < cap:
                used[g] += 1; got.append(i)
            if len(got) >= int(n * q): break
        print(split, "sites", k, "want", int(n * q), "got", len(got), flush=True)
        chosen += got
    rng.shuffle(chosen)
    cols = {c: [t[c][i] for i in chosen] for c in ["gid", "canon", "fold", "n_sites", "nheavy", "gcore"]}
    cols["row"] = chosen
    pq.write_table(pa.table(cols), f"{DATA}/parents_{split}.parquet")
    print(split, "total", len(chosen), "groups", len(set(cols["gcore"])), flush=True)
