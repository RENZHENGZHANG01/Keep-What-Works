"""LIVE (oracle-in-the-loop) editing environment: edit chains of any length, no pre-labelled tree.
Edit rules are those of the tabulated <=2-edit trees (build_tree): the first edit uses the full validated edit (_perform); later edits use _perform, and when validation
fails but the graft is chemically valid, changes the structure and respects the heavy-atom cap, the product is a TERMINAL node (can be queried, cannot be extended).
Each site is edited at most once. Node identity = canonical unmapped psmiles (depth-1 nodes: the _perform psmiles, as in build_tree).
Query accounting: the parent is free, a query = first evaluation of a distinct non-parent node."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .editor import FRAGMENTS, IllegalEditError, _canonical_unmapped, _graft, _inspect_cached, _perform, validate_psmiles
from .paths import ORACLE_PB, ORACLE_TFB

FRAG_IDS = list(FRAGMENTS)
N_FRAG = len(FRAG_IDS)


@dataclass
class Node:
    psmiles: str
    mapped: str | None          # None for terminal nodes
    maxh: int
    used: tuple                 # used site ids
    visited: tuple
    edits: tuple                # sorted ((site_idx, frag_idx), ...)
    terminal: bool

    @property
    def depth(self) -> int:
        return len(self.edits)


def edit_job(a):
    """pure function (runs in a worker pool): one edit step. a = (site_ids, root_psmiles, (mapped, maxh, used, visited, psmiles, terminal), site_idx, frag_idx, depth)."""
    site_ids, root, (mapped, maxh, used, visited, cur, terminal), si, fi, depth = a
    if terminal or mapped is None or not (0 <= si < len(site_ids)):
        return None
    sid = site_ids[si]
    if sid in used:
        return None
    try:
        base, sites = _inspect_cached(mapped, maxh)
    except Exception:
        return None
    site = next((s for s in sites if s.site_id == sid), None)
    if site is None:
        return None
    frag = FRAG_IDS[fi]
    try:
        cand = _graft(base.mol, site, frag)
    except IllegalEditError:
        return None
    if cand.GetNumHeavyAtoms() > maxh:
        return None
    s = _canonical_unmapped(cand)
    if s == cur or s == root:
        return None
    try:
        r = _perform(base, site, frag, used, visited)
    except IllegalEditError:
        r = None
    if depth == 0:
        if r is None:
            return None
        s = r.psmiles
    if r is None:
        return dict(psmiles=s, mapped=None, maxh=maxh, used=(*used, sid), visited=visited, terminal=True)
    return dict(psmiles=s, mapped=r.mapped_psmiles, maxh=r.max_heavy_atoms, used=r.used_site_ids, visited=r.visited_keys, terminal=False)


class LiveEnv:
    """One task's environment: node bookkeeping + query trace (ordered distinct queried non-parent nodes with PB / audit values)."""

    def __init__(self, t: dict, K: int | None = None):
        self.site_ids = list(t["site_ids"])
        self.n_sites = len(self.site_ids)
        self.root = t["parent"]
        v = validate_psmiles(self.root)
        assert v.mapped_psmiles == t["root_mapped"], "root mapping differs from the tabulated tree"
        self.K = self.n_sites if K is None else min(K, self.n_sites)
        self.root_node = Node(self.root, v.mapped_psmiles, v.max_heavy_atoms, (), (), (), False)
        self.nodes: dict[str, Node] = {self.root: self.root_node}
        self.trace: list[dict] = []       # {"node": psmiles, "edits": ..., "pb": (3,), "tfb": (3,)}
        self.vals: dict[str, tuple] = {}

    def job(self, node: Node, si: int, fi: int):
        return (self.site_ids, self.root, (node.mapped, node.maxh, node.used, node.visited, node.psmiles, node.terminal), int(si), int(fi), node.depth)

    def ingest(self, node: Node, si: int, fi: int, res) -> Node | None:
        if res is None:
            return None
        n = self.nodes.get(res["psmiles"])
        if n is None:
            n = Node(res["psmiles"], res["mapped"], res["maxh"], res["used"], res["visited"], tuple(sorted(node.edits + ((int(si), int(fi)),))), res["terminal"])
            self.nodes[n.psmiles] = n
        elif n.terminal and not res["terminal"]:          # reached again by a path that allows extension
            n.mapped, n.maxh, n.used, n.visited, n.terminal = res["mapped"], res["maxh"], res["used"], res["visited"], False
        return n

    def apply(self, node: Node, si: int, fi: int) -> Node | None:      # local (in-process) edit
        return self.ingest(node, si, fi, edit_job(self.job(node, si, fi)))

    def can_extend(self, node: Node) -> bool:
        return (not node.terminal) and node.mapped is not None and node.depth < self.K

    def record(self, node: Node, pb, tfb) -> bool:
        """register the evaluation of `node`; True if this is a new query."""
        if node.psmiles == self.root or node.psmiles in self.vals:
            return False
        self.vals[node.psmiles] = (np.asarray(pb, np.float32), np.asarray(tfb, np.float32))
        self.trace.append(dict(node=node.psmiles, edits=node.edits, pb=self.vals[node.psmiles][0], tfb=self.vals[node.psmiles][1]))
        return True

    @property
    def n_queries(self) -> int:
        return len(self.trace)


class OracleCPU:
    """main (polyBERT 3-seed ensemble) + audit (TF-B) oracle on the CPU for per-task worker processes (no torch threads in forks: set threads to 1)."""
    def __init__(self, device: str = "cpu", cache: dict | None = None, partner: str = ORACLE_TFB):
        import torch
        torch.set_num_threads(1)
        from .oracle import load_oracle
        from .tasks import MIDX
        self.pb = load_oracle(ORACLE_PB, device)
        self.tb = load_oracle(partner, device)
        self.midx = MIDX
        self.cache = {} if cache is None else cache

    def score(self, smiles: list[str]):
        import torch
        new = [s for s in dict.fromkeys(smiles) if s not in self.cache]
        if new:
            with torch.no_grad():
                a = self.pb.predict(new)[:, self.midx]; b = self.tb.predict(new)[:, self.midx]
            for s, x, y in zip(new, a, b):
                self.cache[s] = (x.astype(np.float32), y.astype(np.float32))
        return [self.cache[s] for s in smiles]

