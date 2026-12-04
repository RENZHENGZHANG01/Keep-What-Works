"""Goal-conditioned pointer policy over legal (site, fragment) edits (+STOP), with tabulated-tree experts."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem

from .editor import FRAGMENTS, _inspect_cached
from .oracle import N_CHG, N_DEG, N_ELEM, N_HS, N_HYB, graph_arrays_mol
from .tasks import NP, Goal, Tree

MAX_SITES, N_FRAG = 8, len(FRAGMENTS)      # 19 or 40 fragments (KWW_FRAGSET)
N_ACT = MAX_SITES * N_FRAG + 1  # last index = STOP
STOP = N_ACT - 1
GOAL_DIM = NP * 7 + 4
G_STEP1, G_SEEN, G_DEPTH = NP * 7 + 1, NP * 7 + 2, NP * 7 + 3
CLIP = 10.0


# ---------------------------------------------------------------- state featurisation
def state_arrays(mapped: str, site_ids: list[str], used_ids: tuple[str, ...]) -> dict:
    _, sites = _inspect_cached(mapped, 128)
    mol = Chem.MolFromSmiles(mapped)
    x6, ei, et = graph_arrays_mol(mol)
    map2idx = {a.GetAtomMapNum(): a.GetIdx() for a in mol.GetAtoms()}
    role = np.zeros(mol.GetNumAtoms(), np.int16)
    anchor = np.full(MAX_SITES, -1, np.int16)
    comp = []
    for site in sites:
        slot = site_ids.index(site.site_id)
        used = site.site_id in used_ids
        a = map2idx[site.anchor_map]
        anchor[slot] = a
        role[a] = 3 if used else 1
        for m in site.component_maps:
            i = map2idx[m]
            role[i] = 4 if used else 2
            comp.append((slot, i))
    return dict(x=np.concatenate([x6, role[:, None]], 1).astype(np.int8), ei=ei.astype(np.int16), et=et.astype(np.int8),
                anchor=anchor, comp=np.array(comp, np.int16).reshape(-1, 2))


def tree_states(t: dict) -> dict:
    """Precompute featurised states of the parent and of every depth-1 child."""
    sids = t["site_ids"]
    d1 = []
    for k, m in enumerate(t["d1_mapped"]):
        d1.append(state_arrays(m, sids, (sids[int(t["t1_site"][k])],)))
    return dict(x0=state_arrays(t["root_mapped"], sids, ()), d1=d1)


def collate_states(states: list[dict]) -> dict:
    xs, eis, ets, bidx, anchors, cb, cn = [], [], [], [], [], [], []
    off = 0
    for b, s in enumerate(states):
        n = len(s["x"])
        xs.append(s["x"]); eis.append(s["ei"].astype(np.int64) + off); ets.append(s["et"]); bidx.append(np.full(n, b, np.int64))
        a = s["anchor"].astype(np.int64)
        anchors.append(np.where(a >= 0, a + off, -1))
        if len(s["comp"]):
            cb.append(s["comp"][:, 0].astype(np.int64) + b * MAX_SITES); cn.append(s["comp"][:, 1].astype(np.int64) + off)
        off += n
    cat = lambda l, dt=None: torch.from_numpy(np.concatenate(l).astype(np.int64) if dt is None else np.concatenate(l))
    return dict(x=cat(xs), ei=torch.from_numpy(np.concatenate(eis, 1)), et=cat(ets), bidx=cat(bidx), nb=len(states),
                anchor=torch.from_numpy(np.stack(anchors)),
                comp_slot=torch.from_numpy(np.concatenate(cb)) if cb else torch.zeros(0, dtype=torch.long),
                comp_node=torch.from_numpy(np.concatenate(cn)) if cn else torch.zeros(0, dtype=torch.long))


# ---------------------------------------------------------------- goal / feedback features
def goal_feats(goal: Goal, f0: np.ndarray, v: np.ndarray, scales: np.ndarray, mu: np.ndarray, sd: np.ndarray,
               step: int, feedback: bool = True, depth: int = 0) -> np.ndarray:
    f = np.zeros(GOAL_DIM, np.float32)
    seen = feedback or step == 0
    for j in range(NP):
        o = 7 * j
        if j in goal.req:
            lo, hi, s = goal.lo[j], goal.hi[j], scales[j]
            f[o] = 1.0
            if seen:
                f[o + 1] = np.clip((lo - v[j]) / s, -CLIP, CLIP); f[o + 2] = np.clip((v[j] - hi) / s, -CLIP, CLIP)
                f[o + 3] = float(lo <= v[j] <= hi)
            f[o + 4] = np.clip((lo - f0[j]) / s, -3 * CLIP, 3 * CLIP) / 3; f[o + 5] = np.clip((hi - f0[j]) / s, -3 * CLIP, 3 * CLIP) / 3
        f[o + 6] = (f0[j] - mu[j]) / sd[j]
    f[NP * 7 + min(step, 1)] = 1.0
    f[G_SEEN] = float(seen)
    if depth >= 2:                                   # deep (multi-step) editors only; depth<=1 inputs are bit-identical to the 2-step models
        f[G_DEPTH] = (depth - 1) / 6.0
    return f


# ---------------------------------------------------------------- experts from the tabulated tree
def expert_step1(tr: Tree, ok: np.ndarray, pot: np.ndarray):
    """Target distribution over first actions k (len n1): 1-step solvers > 2-step solvers > best potential."""
    t = tr.t
    s1 = ok[t["t1_node"]]
    if s1.any():
        return s1 / s1.sum(), "one"
    r2 = np.zeros(tr.n1, bool)
    for k in range(tr.n1):
        c = tr.continuations(k)
        if len(c) and ok[t["t2_node"][c]].any():
            r2[k] = True
    if r2.any():
        return r2 / r2.sum(), "two"
    p = pot[t["t1_node"]]
    best = p >= p.max() - 1e-9
    return best / best.sum(), "none"


def expert_step2(tr: Tree, k: int, ok: np.ndarray, pot: np.ndarray):
    """Distribution over {STOP} u continuations (indices into t2 arrays) after first action k.
    Returns (stop_prob, idx array, probs array)."""
    t = tr.t
    n1k = t["t1_node"][k]
    if ok[n1k]:
        return 1.0, np.zeros(0, np.int64), np.zeros(0)
    c = tr.continuations(k)
    if len(c) == 0:
        return 1.0, c, np.zeros(0)
    nodes = t["t2_node"][c]
    s = ok[nodes]
    if s.any():
        return 0.0, c[s], np.full(s.sum(), 1.0 / s.sum())
    p = pot[nodes]
    if p.max() > pot[n1k] + 1e-9:
        b = p >= p.max() - 1e-9
        return 0.0, c[b], np.full(b.sum(), 1.0 / b.sum())
    return 1.0, c, np.zeros(len(c))


def legal_mask_step1(tr: Tree) -> np.ndarray:
    m = np.zeros((MAX_SITES, N_FRAG), bool)
    m[tr.t["t1_site"], tr.t["t1_frag"]] = True
    return m


def legal_mask_step2(tr: Tree, k: int) -> np.ndarray:
    m = np.zeros((MAX_SITES, N_FRAG), bool)
    c = tr.continuations(k)
    if len(c):
        m[tr.t["t2_site"][c], tr.t["t2_frag"][c]] = True
    return m


# ---------------------------------------------------------------- model
class Policy(nn.Module):
    def __init__(self, d=192, layers=5):
        super().__init__()
        dims = [N_ELEM, N_DEG, N_CHG, N_HS, N_HYB, 4, 5]
        self.emb = nn.ModuleList(nn.Embedding(k, d) for k in dims)
        self.eemb = nn.Embedding(9, d)
        self.mlps = nn.ModuleList(nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.eps = nn.Parameter(torch.zeros(layers))
        self.gproj = nn.Sequential(nn.Linear(2 * d, d), nn.GELU())
        self.ctx = nn.Sequential(nn.Linear(GOAL_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.cmix = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))
        self.site = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Linear(d, d))
        self.frag = nn.Embedding(N_FRAG, d)
        self.wa, self.wb, self.wc = nn.Linear(d, d), nn.Linear(d, d, bias=False), nn.Linear(d, d)
        self.out = nn.Linear(d, 1)
        self.dhead = nn.Linear(d, NP)
        self.stop = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.d = d

    def forward(self, b: dict, gf: torch.Tensor, aux: bool = False):
        """-> raw logits (B, N_ACT) [and predicted per-action value changes (B, S, F, 3) if aux]; mask outside."""
        x = b["x"]
        h = sum(e(x[:, i]) for i, e in enumerate(self.emb))
        ee = self.eemb(b["et"])
        ei = b["ei"]
        for l, (mlp, norm) in enumerate(zip(self.mlps, self.norms)):
            agg = torch.zeros_like(h).index_add_(0, ei[1], F.relu(h[ei[0]] + ee))
            h = h + mlp(norm((1 + self.eps[l]) * h + agg))
        nb, d = b["nb"], self.d
        ones = torch.ones(len(h), device=h.device, dtype=h.dtype)
        s = torch.zeros(nb, d, device=h.device, dtype=h.dtype).index_add_(0, b["bidx"], h)
        cnt = torch.zeros(nb, device=h.device, dtype=h.dtype).index_add_(0, b["bidx"], ones)
        g = self.gproj(torch.cat([s / 30.0, s / cnt.clamp(min=1)[:, None]], -1))
        c = self.cmix(torch.cat([g, self.ctx(gf)], -1))                       # (B, d)
        anchor = b["anchor"]                                                   # (B, S)
        ha = torch.where((anchor >= 0).unsqueeze(-1), h[anchor.clamp(min=0)], torch.zeros(1, device=h.device, dtype=h.dtype))
        cs = torch.zeros(nb * MAX_SITES, d, device=h.device, dtype=h.dtype).index_add_(0, b["comp_slot"], h[b["comp_node"]])
        cc = torch.zeros(nb * MAX_SITES, device=h.device, dtype=h.dtype).index_add_(0, b["comp_slot"], torch.ones(len(b["comp_slot"]), device=h.device, dtype=h.dtype))
        hc = (cs / cc.clamp(min=1)[:, None]).view(nb, MAX_SITES, d)
        u = self.site(torch.cat([ha, hc, c[:, None, :].expand(-1, MAX_SITES, -1)], -1))   # (B, S, d)
        z = F.gelu(self.wa(u)[:, :, None, :] + self.wb(self.frag.weight)[None, None] + self.wc(c)[:, None, None, :])
        logits = self.out(z).squeeze(-1).reshape(nb, MAX_SITES * N_FRAG)
        out = torch.cat([logits, self.stop(c)], -1)
        return (out, self.dhead(z)) if aux else out


def masked_logits(logits: torch.Tensor, mask: torch.Tensor, allow_stop: torch.Tensor) -> torch.Tensor:
    """mask: (B, S, F) bool; allow_stop: (B,) bool."""
    m = torch.cat([mask.reshape(len(mask), -1), allow_stop[:, None]], -1)
    return logits.masked_fill(~m, -1e9)


def delta_target_step1(tr: Tree, scales: np.ndarray) -> np.ndarray:
    d = np.full((MAX_SITES, N_FRAG, NP), np.nan, np.float32)
    d[tr.t["t1_site"], tr.t["t1_frag"]] = (tr.vals[tr.t["t1_node"]] - tr.f0) / scales
    return d


def delta_target_step2(tr: Tree, k: int, scales: np.ndarray) -> np.ndarray:
    d = np.full((MAX_SITES, N_FRAG, NP), np.nan, np.float32)
    c = tr.continuations(k)
    if len(c):
        d[tr.t["t2_site"][c], tr.t["t2_frag"][c]] = (tr.vals[tr.t["t2_node"][c]] - tr.vals[tr.t["t1_node"][k]]) / scales
    return d
