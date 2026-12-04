"""Shared helpers of the live experiments: the frozen test tasks and per-task success from query traces."""
import os, sys, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import LIB, LIVE as OUT_ROOT, LT_FROZEN, families  # noqa: F401

BUD = [1, 2, 3, 5, 10, 20, 50]
FAMILIES = families()


def load_lt(limit_tasks: int = 0, with_audit: bool = True):
    """-> trees (parents; trees[i].t holds site ids / root / mapped root and .f0 the parent values), goal scales, tasks (j, parent index, goal), audit values of the parents.
    The 4,000 tasks (S4000) are frozen in LT_FROZEN; every library and setting evaluates exactly these tasks."""
    from types import SimpleNamespace
    d = pickle.load(open(LT_FROZEN, "rb"))
    trees = {i: SimpleNamespace(t=p["t"], f0=p["f0"]) for i, p in d["parents"].items()}
    aud = {i: p["aud"] for i, p in d["parents"].items()}
    lt = d["tasks"][:limit_tasks] if limit_tasks else d["tasks"]
    return trees, d["scales"], lt, aud


def task_success(trace, goal, parent_pb, parent_tfb):
    """-> (n_q_main, n_q_robust): 1-based query index of the first main / robust success (inf if none) from a trace [{'pb','tfb'}, ...]."""
    nm = nr = np.inf
    for k, q in enumerate(trace, 1):
        ok = bool(goal.ok(np.asarray(q["pb"])))
        if ok and nm == np.inf:
            nm = k
        if ok and nr == np.inf and bool(goal.ok(parent_pb + (np.asarray(q["tfb"]) - parent_tfb))):
            nr = k
        if nm < np.inf and nr < np.inf:
            break
    return nm, nr


def success_curve(q, buds=BUD):
    q = np.asarray(q, float)
    return np.array([(q <= b).mean() for b in buds])
