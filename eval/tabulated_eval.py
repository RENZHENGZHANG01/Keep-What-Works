"""Control: tabulated evaluation (pre-labelled <=2-edit trees) of the same editor checkpoints on the same 4,000 tasks with the supervised-stage rollout protocol (48 rollouts),
for comparison with the live runs capped at K=2 edits (run under KWW_FRAGSET=19, which has the tabulated test trees).
usage: tabulated_eval.py FAMILY SEED [--limit N]   -> <live dir>/tab/FAMILY_sSEED.pkl (per-task number of queries to the first main / robust success)"""
import argparse, os, sys, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from live_common import BUD, FAMILIES, OUT_ROOT, load_lt, success_curve
ap = argparse.ArgumentParser(); ap.add_argument("family"); ap.add_argument("seed", type=int); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--n_roll", type=int, default=48)
args = ap.parse_args()
import torch
from kww.policy import Policy
from kww.evalpol import rollout_queries
from kww.tasks import get_scales, load_split
_, scales, lt, aud = load_lt(args.limit)
trees = load_split("test", "pb")      # the tabulated test trees (parent index = index of the frozen tasks)
_, mu, sd = get_scales("pb")
ck = torch.load(FAMILIES[args.family][args.seed], map_location="cpu", weights_only=False)
is_text = ck.get("kind") == "qwen"
if is_text:
    from kww.qwenpolicy import QwenPolicy, TextStates
    net = QwenPolicy(ck["path"], ck["lora_r"], ck["lora_alpha"], dev="cuda", grad_ckpt=False)
    net.load_trainable(ck["trainable"])
    used = sorted({i for _, i, _ in lt}); pos = {i: n for n, i in enumerate(used)}
    states = TextStates([trees[i] for i in used])
    tasks = [(trees[i], g, pos[i]) for j, i, g in lt]
else:
    net = Policy(ck["d"], ck["layers"]).cuda(); net.load_state_dict(ck["state"])
    from kww.policy import tree_states
    used = sorted({i for _, i, _ in lt}); pos = {i: n for n, i in enumerate(used)}
    states = [tree_states(trees[i].t) for i in used]
    tasks = [(trees[i], g, pos[i]) for j, i, g in lt]
net.eval()
t0 = time.time()
res = {}
import copy
A = load_split("test", "tfb")
for mode in ("main", "robust"):
    tk = []
    for (tr, g, si), (j, i, g0) in zip(tasks, lt):
        gg = g0
        if mode == "robust":
            gg = copy.copy(g0); gg.extra = gg.ok(tr.vals[0] + A[i].vals - A[i].vals[0])
        tk.append((tr, gg, si))
    q = rollout_queries(net, tk, states, scales, mu, sd, feedback=True, n_roll=args.n_roll, dev="cuda", seed=args.seed)
    res[mode] = q
    print(mode, "success@", dict(zip(BUD, np.round(success_curve(q), 3))), f"{time.time()-t0:.0f}s", flush=True)
os.makedirs(f"{OUT_ROOT}/tab", exist_ok=True)
pickle.dump(dict(j=[j for j, _, _ in lt], **res), open(f"{OUT_ROOT}/tab/{args.family}_s{args.seed}.pkl", "wb"))
