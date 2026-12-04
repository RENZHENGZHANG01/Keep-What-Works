"""Goals (windows on property values), tabulated edit trees with oracle values, goal scales."""
from __future__ import annotations

import glob
import os
import pickle
from dataclasses import dataclass

import numpy as np

from .chem import PROPS
from .paths import DATA, MAIN_PROPS, REQSET

import itertools

MAIN = MAIN_PROPS.split(",")       # three main properties, or six in the six-property setting
NP = len(MAIN)
MIDX = [PROPS.index(p) for p in MAIN]
ALL_SETS = [c for k in (2, 3) for c in itertools.combinations(range(NP), k)]
ORIG_SETS = [(0, 1), (0, 2), (1, 2), (0, 1, 2)]  # Tg+Egc, Tg+Eea, Egc+Eea, all three (always trained on)
_others = [s for s in ALL_SETS if s not in ORIG_SETS]
_perm = np.random.default_rng(7).permutation(len(_others))
HELD_SETS = sorted(_others[i] for i in _perm[:max(2, len(_others) // 4)]) if _others else []   # request sets never seen in training
TRAIN_SETS = [s for s in ALL_SETS if s not in HELD_SETS]
_REQ = {"train": TRAIN_SETS, "heldout": HELD_SETS, "all": ALL_SETS, "orig": ORIG_SETS}
REQUEST_SETS = _REQ[REQSET]
D_CAP, ETA = 10.0, 0.25


class Tree:
    """One parent's tree with oracle values for its main properties (n_nodes x 3, float32)."""

    def __init__(self, t: dict, vals: np.ndarray):
        self.t = t
        self.vals = vals.astype(np.float32)[:, MIDX]
        self.all_vals = vals
        self.n_nodes = len(t["smiles"])
        self.n1 = len(t["t1_node"])
        self.d1_nodes = np.unique(t["t1_node"])
        self.d2_nodes = np.unique(t["t2_node"])
        # continuation index: first action k -> unique d2 nodes
        order = np.argsort(t["t2_first"], kind="stable")
        self._cont = {}
        if len(order):
            f = t["t2_first"][order]
            cuts = np.flatnonzero(np.diff(f)) + 1
            for grp in np.split(order, cuts):
                self._cont[int(t["t2_first"][grp[0]])] = grp
        self.f0 = self.vals[0]

    def continuations(self, k: int) -> np.ndarray:
        """Indices into t2_* arrays of the second actions available after first action k."""
        return self._cont.get(int(k), np.zeros(0, dtype=np.int64))


def load_split(split: str, tag: str, limit: int | None = None, pattern: str = "*", light: bool = False) -> list[Tree]:
    """light=True drops the node-smiles list and the all-property value matrix after each tree is built (training / live scripts never read them; n_nodes is kept)."""
    out = []
    for f in sorted(glob.glob(f"{DATA}/trees/{split}_{pattern}.pkl")):
        vf = f"{DATA}/values_{tag}/{os.path.basename(f)[:-4]}.npy"
        if not os.path.exists(vf):
            continue
        trees = pickle.load(open(f, "rb"))
        vals = np.load(vf)
        off = 0
        for t in trees:
            n = len(t["smiles"])
            tr = Tree(t, vals[off:off + n]); off += n
            if light:
                t["smiles"] = None; tr.all_vals = None
            out.append(tr)
        if limit and len(out) >= limit:
            break
    return out[:limit] if limit else out


@dataclass
class Goal:
    req: tuple          # requested property indices (into MAIN)
    lo: np.ndarray      # (NP,) NaN where not requested
    hi: np.ndarray
    fix: tuple          # indices initially violated
    keep: tuple         # indices initially satisfied
    tier: int = 1

    def ok(self, v: np.ndarray) -> np.ndarray:
        """v: (..., NP) -> bool (...,) all requested properties inside their closed intervals."""
        m = np.ones(v.shape[:-1], bool)
        for j in self.req:
            m &= (v[..., j] >= self.lo[j]) & (v[..., j] <= self.hi[j])
        return m

    def dist(self, v: np.ndarray, scales: np.ndarray) -> np.ndarray:
        """capped normalised distance per property, (..., NP); 0 for unrequested."""
        d = np.zeros(v.shape, np.float32)
        for j in self.req:
            viol = np.maximum(self.lo[j] - v[..., j], 0) + np.maximum(v[..., j] - self.hi[j], 0)
            d[..., j] = np.minimum(viol / scales[j], D_CAP)
        return d

    def potential(self, v: np.ndarray, scales: np.ndarray) -> np.ndarray:
        d = self.dist(v, scales)[..., list(self.req)]
        return -d.max(-1) - ETA * d.mean(-1)


def sample_goal(f0: np.ndarray, scales: np.ndarray, rng: np.random.Generator, keep_h: float = 2.0,
                win: float = 2.0, shifts=(1.0, 2.0, 3.0), req=None) -> Goal:
    """Parent-relative mixed goal: keep-intervals contain the parent value; fix-intervals exclude it.
    Only the parent's oracle values and training-fold scales are used (no child information)."""
    req = REQUEST_SETS[rng.integers(len(REQUEST_SETS))] if req is None else req
    nfix = 1 if len(req) == 2 else int(rng.integers(1, 3))
    fix = tuple(sorted(rng.choice(req, nfix, replace=False)))
    keep = tuple(j for j in req if j not in fix)
    lo = np.full(NP, np.nan, np.float32); hi = np.full(NP, np.nan, np.float32)
    for j in keep:
        a = rng.uniform(0.25, 1.75)
        lo[j] = f0[j] - keep_h * scales[j] * a; hi[j] = f0[j] + keep_h * scales[j] * (2 - a)
    for j in fix:
        m = rng.choice(shifts) * scales[j]; w = win * scales[j]
        if rng.random() < 0.5:
            lo[j], hi[j] = f0[j] + m, f0[j] + m + w
        else:
            lo[j], hi[j] = f0[j] - m - w, f0[j] - m
    return Goal(tuple(req), lo, hi, fix, keep)


def okmask(g, tr):
    """node-wise success; if the goal carries an `extra` mask (second oracle, robust evaluation) both must hold."""
    m = g.ok(tr.vals)
    ex = getattr(g, "extra", None)
    return m & ex if ex is not None else m


def get_scales(tag: str):
    """(scales, mu, sd) of the main properties: robust single-edit change scales and parent mean / std (written by data_prep/goal_scales.py, stored for all ten properties)."""
    z = np.load(f"{DATA}/scales_{tag}.npz")
    return z["scales"][MIDX], z["mu"][MIDX], z["sd"][MIDX]
