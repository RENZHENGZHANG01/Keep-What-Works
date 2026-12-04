"""Replay datasets: the two-edit expert losses of the supervised stage on the tabulated train trees (same samples as train_sft.py / train_sft_qwen.py)."""
import os, sys, glob, pickle
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from kww.paths import DATA
from kww.tasks import sample_goal
from kww.policy import (N_ACT, N_FRAG, STOP, goal_feats, expert_step1, expert_step2, legal_mask_step1, legal_mask_step2, delta_target_step1,
                         delta_target_step2, collate_states)


def load_states(pattern="0*"):
    out = []
    for f in sorted(glob.glob(f"{DATA}/states/train_{pattern}.pkl")):
        if os.path.exists(f"{DATA}/values_pb/{os.path.basename(f)[:-4]}.npy"):
            out += pickle.load(open(f, "rb"))
    return out


class GraphReplay(torch.utils.data.Dataset):
    epoch = 0

    def __init__(self, trees, states, scales, mu, sd, seed, goals=6):
        self.tr, self.st, self.scales, self.mu, self.sd, self.seed, self.goals = trees, states, scales, mu, sd, seed, goals

    def __len__(self): return len(self.tr)

    def __getitem__(self, i):
        tr, st = self.tr[i], self.st[i]; scales, mu, sd = self.scales, self.mu, self.sd
        rng = np.random.default_rng((self.seed * 1000003 + GraphReplay.epoch) * 100003 + i)
        S, G, M, A, T, W, D = [], [], [], [], [], [], []
        for _ in range(self.goals):
            goal = sample_goal(tr.f0, scales, rng, keep_h=float(rng.choice([1.0, 2.0, 3.0])), win=float(rng.choice([1.0, 2.0, 3.0])))
            ok = goal.ok(tr.vals); ok[0] = False
            pot = goal.potential(tr.vals, scales)
            e1, kind = expert_step1(tr, ok, pot)
            w = 0.5 if kind == "none" else 1.0
            tgt = np.zeros(N_ACT, np.float32)
            for k in np.flatnonzero(e1): tgt[int(tr.t["t1_site"][k]) * N_FRAG + int(tr.t["t1_frag"][k])] += e1[k]
            S.append(st["x0"]); G.append(goal_feats(goal, tr.f0, tr.vals[0], scales, mu, sd, 0, True))
            M.append(legal_mask_step1(tr)); A.append(False); T.append(tgt); W.append(w); D.append(delta_target_step1(tr, scales))
            ks = {int(rng.choice(tr.n1, p=e1)), int(rng.integers(tr.n1))}
            for k in ks:
                sp, idx, p = expert_step2(tr, k, ok, pot)
                t2 = np.zeros(N_ACT, np.float32); t2[STOP] = sp
                for ix, pp in zip(idx, p): t2[int(tr.t["t2_site"][ix]) * N_FRAG + int(tr.t["t2_frag"][ix])] += pp
                if t2.sum() < 0.5: continue
                S.append(st["d1"][k]); G.append(goal_feats(goal, tr.f0, tr.vals[tr.t["t1_node"][k]], scales, mu, sd, 1, True))
                M.append(legal_mask_step2(tr, k)); A.append(True); T.append(t2); W.append(w * (1.0 if kind != "none" else 0.5)); D.append(delta_target_step2(tr, k, scales))
        return S, G, M, A, T, W, D


def graph_replay_collate(batch):
    S = [s for b in batch for s in b[0]]
    cat = lambda j: [x for b in batch for x in b[j]]
    return (collate_states(S), torch.from_numpy(np.stack(cat(1))), torch.from_numpy(np.stack(cat(2))), torch.tensor(cat(3)),
            torch.from_numpy(np.stack(cat(4))), torch.tensor(cat(5), dtype=torch.float32), torch.from_numpy(np.stack(cat(6))))


class QwenReplay(torch.utils.data.Dataset):
    epoch = 0

    def __init__(self, trees, scales, mu, sd, seed, goals=6):
        self.tr, self.scales, self.mu, self.sd, self.seed, self.goals = trees, scales, mu, sd, seed, goals

    def __len__(self): return len(self.tr)

    def __getitem__(self, i):
        from kww.qwenpolicy import build_text, tagged_smiles
        tr = self.tr[i]; t = tr.t; scales, mu, sd = self.scales, self.mu, self.sd
        rng = np.random.default_rng((self.seed * 1000003 + QwenReplay.epoch) * 100003 + i)
        x0 = tagged_smiles(t["root_mapped"], t["site_ids"], ()); d1c = {}
        def d1(k):
            if k not in d1c: d1c[k] = tagged_smiles(t["d1_mapped"][k], t["site_ids"], (t["site_ids"][int(t["t1_site"][k])],))
            return d1c[k]
        S, T, W, M, A = [], [], [], [], []
        for _ in range(self.goals):
            goal = sample_goal(tr.f0, scales, rng, keep_h=float(rng.choice([1.0, 2.0, 3.0])), win=float(rng.choice([1.0, 2.0, 3.0])))
            ok = goal.ok(tr.vals); ok[0] = False; pot = goal.potential(tr.vals, scales)
            e1, kind = expert_step1(tr, ok, pot); w = 0.5 if kind == "none" else 1.0
            tgt = np.zeros(N_ACT, np.float32)
            for k in np.flatnonzero(e1): tgt[int(t["t1_site"][k]) * N_FRAG + int(t["t1_frag"][k])] += e1[k]
            S.append(build_text(x0, goal_feats(goal, tr.f0, tr.vals[0], scales, mu, sd, 0, True), 0)); T.append(tgt); W.append(w)
            M.append(legal_mask_step1(tr)); A.append(False)
            for k in {int(rng.choice(tr.n1, p=e1)), int(rng.integers(tr.n1))}:
                sp, idx, p = expert_step2(tr, k, ok, pot)
                t2 = np.zeros(N_ACT, np.float32); t2[STOP] = sp
                for ix, pp in zip(idx, p): t2[int(t["t2_site"][ix]) * N_FRAG + int(t["t2_frag"][ix])] += pp
                if t2.sum() < 0.5: continue
                gf = goal_feats(goal, tr.f0, tr.vals[t["t1_node"][k]], scales, mu, sd, 1, True)
                S.append(build_text(d1(k), gf, 1)); T.append(t2); W.append(w * (1.0 if kind != "none" else 0.5)); M.append(legal_mask_step2(tr, k)); A.append(True)
        return S, T, W, M, A


def qwen_replay_collate(b):
    c = lambda j: [x for r in b for x in r[j]]
    return c(0), torch.from_numpy(np.stack(c(1))), torch.tensor(c(2), dtype=torch.float32), torch.from_numpy(np.stack(c(3))), torch.tensor(c(4))
