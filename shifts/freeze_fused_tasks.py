"""Freezes the fused-ring test set (40-fragment library): 1,000 fused-ring test parents (family-disjoint test fold, <=60 heavy atoms, 1-8 sites, not a training parent of the main line)
x 4 medium goals = 4,000 tasks, with the site-count allocation of S4000 (50/150/200/200/150/100/75/75 parents for 1-8 sites). Parent values (main PB3 and audit TF-B) come from the
oracles the live runs query; goal scales are the main-line scales.
usage: KWW_SETTING=fused KWW_FRAGSET=40 python shifts/freeze_fused_tasks.py   (needs <root>/fused/data/trees/test_f_*.pkl, see README)  -> <root>/lib40/live_fused/lt_fused4000.pkl"""
import os, sys, glob, pickle
import numpy as np
import pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import DATA_ROOT, FUSED_DIR, LT_FROZEN, SETTING
from kww.tasks import get_scales, sample_goal
from kww.live import OracleCPU

assert SETTING == "fused" and not os.path.exists(LT_FROZEN), LT_FROZEN
trees = []
for f in sorted(glob.glob(f"{FUSED_DIR}/data/trees/test_f_*.pkl")):
    trees += [dict(t={k: x[k] for k in ("site_ids", "parent", "root_mapped")}, gid=x["gid"]) for x in pickle.load(open(f, "rb"))]
print("fused test parents", len(trees))
ns = np.array([len(x["t"]["site_ids"]) for x in trees]); print("site counts", np.bincount(ns))
train_canon = set(pq.read_table(f"{DATA_ROOT}/lib19/data/parents_train.parquet").column("canon").to_pylist())
overlap = {i for i, x in enumerate(trees) if x["t"]["parent"] in train_canon}; print("overlap with main-line training parents:", len(overlap))
quota = dict(zip(range(1, 9), (50, 150, 200, 200, 150, 100, 75, 75)))
rng = np.random.default_rng(11); chosen = []
for s, q in quota.items():
    idx = [i for i in np.flatnonzero(ns == s) if i not in overlap]
    assert len(idx) >= q, (s, len(idx))
    chosen += list(rng.choice(idx, q, replace=False))
chosen = sorted(int(i) for i in chosen)
scales, mu, sd = get_scales("pb")
sc = OracleCPU("cpu").score([trees[i]["t"]["parent"] for i in chosen])
parents = {i: dict(t=trees[i]["t"], f0=sc[k][0], aud=sc[k][1]) for k, i in enumerate(chosen)}
grng = np.random.default_rng(2026); tasks = []
for i in chosen:
    for _ in range(4):
        tasks.append((len(tasks), i, sample_goal(parents[i]["f0"], scales, grng, keep_h=2.0, win=2.0, shifts=(1.0, 2.0, 3.0))))
os.makedirs(os.path.dirname(LT_FROZEN), exist_ok=True)
pickle.dump(dict(parents=parents, tasks=tasks, scales=scales), open(LT_FROZEN + ".tmp", "wb")); os.replace(LT_FROZEN + ".tmp", LT_FROZEN)
print("frozen", len(parents), "parents,", len(tasks), "tasks ->", LT_FROZEN)
