"""Policy forward pass and query-budgeted evaluation of a policy on tabulated two-edit trees (exact oracle-query accounting)."""
from __future__ import annotations

import numpy as np
import torch

from .policy import G_STEP1, N_ACT, N_FRAG, STOP, collate_states, goal_feats, legal_mask_step1, legal_mask_step2, masked_logits
from .tasks import okmask


def _forward(net, states, gfs, masks, allow_stop, dev, temperature=1.0):
    if getattr(net, "is_text", False):
        from .qwenpolicy import build_text
        texts = [build_text(st, gf, 1 if gf[G_STEP1] > 0.5 else 0) for st, gf in zip(states, gfs)]
        with torch.no_grad(), torch.autocast(device_type="cuda" if dev == "cuda" else "cpu", dtype=torch.bfloat16):
            raw = torch.cat([net.raw_logits(texts[i:i + 64]) for i in range(0, len(texts), 64)])
        lg = masked_logits(raw.float(), torch.from_numpy(np.stack(masks)).to(dev), torch.tensor(allow_stop, device=dev))
        return torch.log_softmax(lg / temperature, -1)
    b = collate_states(states)
    b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
    gf = torch.from_numpy(np.stack(gfs)).to(dev)
    mask = torch.from_numpy(np.stack(masks)).to(dev)
    lg = masked_logits(net(b, gf).float(), mask, torch.tensor(allow_stop, device=dev))
    return torch.log_softmax(lg / temperature, -1)


@torch.no_grad()
def rollout_queries(net, tasks, states, scales, mu, sd, feedback=True, n_roll=48, temperature=1.0, dev="cuda", seed=0, return_nodes=False):
    """tasks: list of (Tree, Goal, state_idx). Returns array (n_tasks,) = #distinct oracle queries until the first
    satisfying structure is found (inf if none within n_roll rollouts). Rollout 0 is greedy, the rest sampled."""
    rng = np.random.default_rng(seed)
    net.eval()
    out = np.full(len(tasks), np.inf)
    nodes_found = np.full(len(tasks), -1, np.int64)
    CH = 64
    for c0 in range(0, len(tasks), CH):
        chunk = tasks[c0:c0 + CH]
        # step-1 distributions
        lp1 = _forward(net, [states[si]["x0"] for _, _, si in chunk],
                       [goal_feats(g, tr.f0, tr.vals[0], scales, mu, sd, 0, feedback) for tr, g, _ in chunk],
                       [legal_mask_step1(tr) for tr, _, _ in chunk], [False] * len(chunk), dev, temperature).exp().cpu().numpy()
        a1 = np.zeros((len(chunk), n_roll), np.int64)
        for i in range(len(chunk)):
            p = lp1[i] / lp1[i].sum()
            a1[i] = rng.choice(N_ACT, n_roll, p=p); a1[i, 0] = int(np.argmax(p))
        # map action layout -> k (first-action index)
        kmap = []
        for tr, _, _ in chunk:
            kmap.append({(int(s), int(f)): k for k, (s, f) in enumerate(zip(tr.t["t1_site"], tr.t["t1_frag"]))})
        ks = np.array([[kmap[i][(a // N_FRAG, a % N_FRAG)] for a in a1[i]] for i in range(len(chunk))])
        # step-2 distributions for every distinct (task, k)
        req = sorted({(i, int(k)) for i in range(len(chunk)) for k in ks[i]})
        sts, gfs, msks = [], [], []
        for i, k in req:
            tr, g, si = chunk[i]
            v1 = tr.vals[tr.t["t1_node"][k]]
            sts.append(states[si]["d1"][k]); gfs.append(goal_feats(g, tr.f0, v1, scales, mu, sd, 1, feedback))
            msks.append(legal_mask_step2(tr, k))
        lp2 = np.zeros((len(req), N_ACT), np.float32)
        for j0 in range(0, len(req), 1024):
            lp2[j0:j0 + 1024] = _forward(net, sts[j0:j0 + 1024], gfs[j0:j0 + 1024], msks[j0:j0 + 1024],
                                         [True] * len(sts[j0:j0 + 1024]), dev, temperature).exp().cpu().numpy()
        idx2 = {r: j for j, r in enumerate(req)}
        for i, (tr, g, si) in enumerate(chunk):
            ok = okmask(g, tr); ok[0] = False
            queried = set(); found = np.inf; fnode = -1
            c2site = {}
            for r in range(n_roll):
                k = int(ks[i, r])
                n1 = int(tr.t["t1_node"][k])
                p2 = lp2[idx2[(i, k)]]
                p2 = p2 / p2.sum()
                a2 = int(np.argmax(p2)) if r == 0 else int(rng.choice(N_ACT, p=p2))
                if a2 == STOP:
                    term = n1
                else:
                    cont = tr.continuations(k)
                    sel = [ix for ix in cont if tr.t["t2_site"][ix] == a2 // N_FRAG and tr.t["t2_frag"][ix] == a2 % N_FRAG]
                    term = int(tr.t["t2_node"][sel[0]])
                if feedback:
                    queried.add(n1)
                    if ok[n1]:
                        found = len(queried); fnode = n1; break
                    if term != n1:
                        queried.add(term)
                        if ok[term]:
                            found = len(queried); fnode = term; break
                else:
                    queried.add(term)
                    if ok[term]:
                        found = len(queried); fnode = term; break
            out[c0 + i] = found
            nodes_found[c0 + i] = fnode if np.isfinite(found) else -1
    return (out, nodes_found) if return_nodes else out


def success_at(queries: np.ndarray, budgets) -> np.ndarray:
    return np.array([(queries <= B).mean() for B in budgets])
