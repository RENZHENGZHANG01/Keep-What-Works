"""Exhaustive <=2-edit trajectory tree of one parent (structure only; oracle values are attached later)."""
from __future__ import annotations

import numpy as np

from .chem import expand
from .editor import (FRAGMENTS, IllegalEditError, _canonical_unmapped, _graft, _inspect_cached, validate_psmiles)

FRAG_IDS = list(FRAGMENTS)
FRAG_INDEX = {f: i for i, f in enumerate(FRAG_IDS)}


def build_tree(canon_psmiles: str) -> dict:
    v = validate_psmiles(canon_psmiles)
    site_ids = list(v.site_ids)
    sidx = {s: i for i, s in enumerate(site_ids)}
    smiles = [v.psmiles]
    node_of = {v.psmiles: 0}

    def nid(s):
        j = node_of.get(s)
        if j is None:
            j = node_of[s] = len(smiles)
            smiles.append(s)
        return j

    d1 = expand(v)
    t1_site, t1_frag, t1_node, d1_mapped = [], [], [], []
    first_of = {}
    for k, r in enumerate(d1):
        key = (sidx[r.action.site_id], FRAG_INDEX[r.action.fragment_id])
        first_of[key] = k
        t1_site.append(key[0]); t1_frag.append(key[1]); t1_node.append(nid(r.psmiles)); d1_mapped.append(r.mapped_psmiles)
    term = {}  # (k, s2, f2) -> node, only for s2 > s1 computed directly
    for k, r in enumerate(d1):
        s1 = t1_site[k]
        base, sites = _inspect_cached(r.mapped_psmiles, r.max_heavy_atoms)
        mol1 = base.mol
        for site in sites:
            s2 = sidx[site.site_id]
            if site.site_id in r.used_site_ids or s2 < s1:
                continue
            for fi, frag in enumerate(FRAG_IDS):
                try:
                    cand = _graft(mol1, site, frag)
                except IllegalEditError:
                    continue
                if cand.GetNumHeavyAtoms() > r.max_heavy_atoms:
                    continue
                s = _canonical_unmapped(cand)
                if s == r.psmiles or s == v.psmiles:
                    continue
                term[(k, s2, fi)] = nid(s)
    t2_first, t2_site, t2_frag, t2_node = [], [], [], []
    for (k, s2, fi), n in term.items():
        t2_first.append(k); t2_site.append(s2); t2_frag.append(fi); t2_node.append(n)
        # order-swapped twin: apply (s2,fi) first, then (s1,f1)
        s1, f1 = t1_site[k], t1_frag[k]
        k2 = first_of.get((s2, fi))
        if k2 is not None:
            t2_first.append(k2); t2_site.append(s1); t2_frag.append(f1); t2_node.append(n)
    a = lambda x, dt: np.array(x, dtype=dt)
    return dict(parent=v.psmiles, root_mapped=v.mapped_psmiles, site_ids=site_ids, smiles=smiles, d1_mapped=d1_mapped,
                t1_site=a(t1_site, np.int16), t1_frag=a(t1_frag, np.int8), t1_node=a(t1_node, np.int32),
                t2_first=a(t2_first, np.int32), t2_site=a(t2_site, np.int16), t2_frag=a(t2_frag, np.int8),
                t2_node=a(t2_node, np.int32))
