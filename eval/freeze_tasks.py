"""Freezes the 4,000-task test set S4000: 1,000 of the 5,000 test parents (proportional allocation over site counts, 50/150/200/200/150/100/75/75 parents for 1-8 sites)
x 4 goals each (medium tier: keep window h=2, fix window width 2, shifts 1-3 scales; seed 2026), with the parents' main-oracle values and audit-oracle (TF-B) values.
Run once under the 19-fragment library (it uses the tabulated test trees of that library); both libraries then evaluate exactly these tasks.
usage: KWW_FRAGSET=19 python eval/freeze_tasks.py   -> <root>/shared/tasks/lt_s4000.pkl"""
import os, sys, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import LIB, LT_FROZEN
from kww.tasks import load_split, sample_goal, get_scales

assert LIB == "19" and not os.path.exists(LT_FROZEN), (LIB, LT_FROZEN)
trees = load_split("test", "pb")
scales, mu, sd = get_scales("pb")
rng = np.random.default_rng(2026)
tasks = [(i, sample_goal(tr.f0, scales, rng, keep_h=2.0, win=2.0, shifts=(1.0, 2.0, 3.0))) for i, tr in enumerate(trees) for _ in range(4)]

ns = np.array([len(tr.t["site_ids"]) for tr in trees])
prng = np.random.default_rng(11)
chosen = []
for s in np.unique(ns):
    idx = np.flatnonzero(ns == s)
    k = max(1, int(round(1000 * len(idx) / len(trees))))
    chosen += list(prng.choice(idx, min(k, len(idx)), replace=False))
sub = set(int(i) for i in chosen)
lt = [(j, i, g) for j, (i, g) in enumerate(tasks) if i in sub]
audit = load_split("test", "tfb")
parents = {i: dict(t={k: trees[i].t[k] for k in ("site_ids", "parent", "root_mapped")}, f0=trees[i].f0, aud=audit[i].vals[0]) for i in sorted(sub)}
os.makedirs(os.path.dirname(LT_FROZEN), exist_ok=True)
pickle.dump(dict(parents=parents, tasks=lt, scales=scales), open(LT_FROZEN + ".tmp", "wb")); os.replace(LT_FROZEN + ".tmp", LT_FROZEN)
print("frozen", len(parents), "parents,", len(lt), "tasks ->", LT_FROZEN)
