"""Additional train parents (disjoint from parents_train), same site-count quotas; split name 'train_b'."""
import sys, os, random, collections
import pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import DATA
QUOTA = {1: .05, 2: .15, 3: .20, 4: .20, 5: .15, 6: .10, 7: .075, 8: .075}
N, CAP = int(sys.argv[1]), 6
t = pq.read_table(f"{DATA}/rows.parquet", columns=["gid", "canon", "fold", "valid", "n_sites", "nheavy", "gcore"]).to_pydict()
done = set(pq.read_table(f"{DATA}/parents_train.parquet", columns=["gid"]).column("gid").to_pylist())
rng = random.Random(777)
by_site = collections.defaultdict(list)
for i in range(len(t["canon"])):
    if t["fold"][i] == "train" and t["valid"][i] and 1 <= t["n_sites"][i] <= 8 and t["nheavy"][i] <= 60 and t["gid"][i] not in done:
        by_site[t["n_sites"][i]].append(i)
chosen = []
for k, q in QUOTA.items():
    rows = by_site[k]; rng.shuffle(rows); used = collections.Counter(); got = []
    for i in rows:
        if used[t["gcore"][i]] < CAP:
            used[t["gcore"][i]] += 1; got.append(i)
        if len(got) >= int(N * q): break
    print("sites", k, "want", int(N * q), "got", len(got)); chosen += got
rng.shuffle(chosen)
cols = {c: [t[c][i] for i in chosen] for c in ["gid", "canon", "fold", "n_sites", "nheavy", "gcore"]}
cols["row"] = chosen
pq.write_table(pa.table(cols), f"{DATA}/parents_train_b.parquet")
print("total", len(chosen), "groups", len(set(cols["gcore"])))
