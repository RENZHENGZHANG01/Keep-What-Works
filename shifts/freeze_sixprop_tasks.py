"""Freezes the six-property test set: the 1,000 test parents of S4000 x 4 goals drawn from the seven request sets never seen in training (medium tier, seed 2026).
Run once under the 19-fragment library (it reads that library's tabulated test trees): KWW_SETTING=sixprop KWW_FRAGSET=19 KWW_REQSET=heldout python shifts/freeze_sixprop_tasks.py
-> <root>/lib40/live_6p/lt_6p.pkl"""
import os, sys, pickle
import numpy as np
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import DATA_ROOT, LIB, REQSET, SETTING, SHARED
from kww.tasks import load_split, get_scales, sample_goal, REQUEST_SETS, MAIN

assert SETTING == "sixprop" and LIB == "19" and REQSET == "heldout"
OUT = f"{DATA_ROOT}/lib40/live_6p/lt_6p.pkl"
s4 = pickle.load(open(f"{SHARED}/tasks/lt_s4000.pkl", "rb"))
ids = sorted(s4["parents"])
trees = load_split("test", "pb", light=True)
aud = load_split("test", "tfb", light=True)
scales = get_scales("pb")[0]
assert len(scales) == len(MAIN) == 6 and np.allclose(scales[:3], s4["scales"])
parents = {}
for i in ids:
    tr = trees[i]; assert tr.t["parent"] == s4["parents"][i]["t"]["parent"]
    parents[i] = dict(t={k: tr.t[k] for k in ("site_ids", "parent", "root_mapped")}, f0=tr.f0, aud=aud[i].vals[0])
rng = np.random.default_rng(2026)
tasks = []
for i in ids:
    for _ in range(4):
        tasks.append((len(tasks), i, sample_goal(parents[i]["f0"], scales, rng, keep_h=2.0, win=2.0)))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
assert not os.path.exists(OUT)
pickle.dump(dict(parents=parents, tasks=tasks, scales=scales, req_sets=REQUEST_SETS, main=MAIN), open(OUT + ".tmp", "wb")); os.replace(OUT + ".tmp", OUT)
print("frozen", len(parents), "parents,", len(tasks), "tasks; request sets", Counter(g.req for _, _, g in tasks))
