"""Goal scales and parent statistics. sigma_p = 1.4826 * MAD of the single-edit changes of the main oracle over the 30,000 original training parents (19-fragment trees),
for all ten properties; mu / sd = mean / std of the parents' oracle values (inputs of the goal features).
Run under KWW_FRAGSET=19 after labelling (values_pb), then copy DATA/scales_pb.npz to the 40-fragment run directory (the goal scales of both libraries are the same).
usage: python data_prep/goal_scales.py   -> DATA/scales_pb.npz"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import DATA
from kww.tasks import load_split

trees = load_split("train", "pb", pattern="0*")
vals = [tr.all_vals.astype(np.float32) for tr in trees]
d = np.concatenate([v[tr.t["t1_node"]] - v[0] for v, tr in zip(vals, trees)])
scales = 1.4826 * np.median(np.abs(d - np.median(d, 0)), 0)
f0 = np.array([v[0] for v in vals])
np.savez(f"{DATA}/scales_pb.npz", scales=scales, mu=f0.mean(0), sd=f0.std(0), n=len(trees))
print(len(trees), "parents; scales", scales)
