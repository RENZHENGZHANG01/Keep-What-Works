"""Retrospective test of the EDITOR on measured Tg (PolyInfo, ADEPT release). Parents: polymers with >= 2 children that are reachable by one
legal edit of our grammar AND have a measured Tg. Tasks are posed exactly like the benchmark tasks (request set Tg+Egc or Tg+Eea; Tg is the
property to fix, up or down by m = 1, 2, 3 goal scales with a 2-scale window; the other property must stay in a 4-scale window around the
parent's predicted value). The editor's first-step distribution ranks the measured children (probability of a child = sum over the actions
that produce it). A child counts as a success on the MEASURED Tg change only (interval: inside the fix window shifted to the measured parent
value; direction: at least m scales in the requested direction); the kept property has no measurement and is not judged.
Baselines on the same children: uniform random choice, and the main oracle's own ranking (goal potential of its predicted values).
usage: KWW_FRAGSET=19 python validation/rank_experimental_tg.py [nproc]  (GPU; needs the 19-fragment editors)  -> <root>/ext/rank_exp_tg_tasks.pkl (per task: measured children, scores of every ranking) and
<root>/ext/results_editor_rank.md"""
import sys, os, collections, time, pickle
from multiprocessing import Pool
import numpy as np, pyarrow.parquet as pq, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import DATA_ROOT, LIB, ORACLE_PB, families
from kww.tasks import Tree, Goal, get_scales
from kww.policy import Policy, N_FRAG, MAX_SITES, goal_feats, legal_mask_step1, state_arrays
from kww.evalpol import _forward
from kww.oracle import load_oracle

assert LIB == "19"
E = f"{DATA_ROOT}/ext"
OUT_MD = f"{E}/results_editor_rank.md"
FAM = families()
POLICIES = [(f"{label} s{s}", FAM[key][s]) for label, key in (("graph SFT", "graph_sft"), ("graph two-oracle RL", "graph_rl"), ("Qwen3-1.7B SFT", "qwen_sft"), ("Qwen3-1.7B two-oracle RL", "qwen_rl")) for s in range(3)]
rng = np.random.default_rng(0)


def build(c):
    from kww.tree import build_tree
    try:
        return build_tree(c)
    except Exception:
        return None


def make_goals(f0, scales):
    """deterministic goal grid per parent: req in {Tg+Egc, Tg+Eea} x direction x shift."""
    out = []
    for req in ((0, 1), (0, 2)):
        keep = req[1]
        for sgn in (1, -1):
            for m in (1.0, 2.0, 3.0):
                lo = np.full(3, np.nan, np.float32); hi = np.full(3, np.nan, np.float32)
                lo[keep], hi[keep] = f0[keep] - 2 * scales[keep], f0[keep] + 2 * scales[keep]
                if sgn > 0: lo[0], hi[0] = f0[0] + m * scales[0], f0[0] + (m + 2) * scales[0]
                else: lo[0], hi[0] = f0[0] - (m + 2) * scales[0], f0[0] - m * scales[0]
                out.append((Goal(req, lo, hi, (0,), (keep,)), sgn, m))
    return out


def auroc(score, y):
    pos, neg = score[y], score[~y]
    if len(pos) == 0 or len(neg) == 0: return np.nan
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (len(pos) * len(neg)))


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 14
    t0 = time.time()
    T = pq.read_table(f"{E}/tgexp_canon.parquet").to_pydict()
    P = pq.read_table(f"{E}/pairs_tgexp_strict_d1.parquet").to_pydict()
    tg = np.array(T["tg_exp"], float)
    kids = collections.defaultdict(set)
    for i, j in zip(P["i"], P["j"]): kids[i].add(j)
    parents = sorted(i for i, s in kids.items() if len(s) >= 2 and T["valid_strict"][i] and 1 <= T["nsites_strict"][i] <= MAX_SITES)
    with Pool(nproc) as p:
        tt = p.map(build, [T["canon_editor"][i] for i in parents], chunksize=4)
    keep_idx = [n for n, t in enumerate(tt) if t is not None]
    parents = [parents[n] for n in keep_idx]; tt = [tt[n] for n in keep_idx]
    print("parents", len(parents), "trees built", f"{time.time() - t0:.0f}s", flush=True)
    orc = load_oracle(ORACLE_PB, "cuda")
    allsm = [s for t in tt for s in t["smiles"]]
    with torch.no_grad():
        V = orc.predict(allsm)
    del orc; torch.cuda.empty_cache()
    trees, off = [], 0
    for t in tt:
        n = len(t["smiles"]); trees.append(Tree(t, V[off:off + n])); off += n
    scales, mu, sd = get_scales("pb")
    # measured children -> tree node, actions leading to it
    rows = []   # one per (parent, goal): tree idx, goal, sgn, m, child nodes, child exp dTg, actions per child
    for ti, (pi, tr) in enumerate(zip(parents, trees)):
        node_of = {s: n for n, s in enumerate(tr.t["smiles"])}
        d1 = set(int(x) for x in tr.t["t1_node"])
        ch = [(node_of[T["key"][j]], tg[j] - tg[pi], j) for j in sorted(kids[pi]) if T["key"][j] in node_of and node_of[T["key"][j]] in d1]
        if len(ch) < 2: continue
        acts = {n: [int(tr.t["t1_site"][k]) * N_FRAG + int(tr.t["t1_frag"][k]) for k in range(tr.n1) if int(tr.t["t1_node"][k]) == n] for n, _, _ in ch}
        for g, sgn, m in make_goals(tr.f0, scales):
            rows.append((ti, g, sgn, m, [n for n, _, _ in ch], np.array([d for _, d, _ in ch]), [acts[n] for n, _, _ in ch], [j for _, _, j in ch]))
    print("tasks", len(rows), "over", len({r[0] for r in rows}), "parents", flush=True)
    s0 = scales[0]
    succ_int = [((d >= m * s0) & (d <= (m + 2) * s0)) if sgn > 0 else ((d <= -m * s0) & (d >= -(m + 2) * s0)) for _, _, sgn, m, _, d, _, _ in rows]
    succ_dir = [(d >= m * s0) if sgn > 0 else (d <= -m * s0) for _, _, sgn, m, _, d, _, _ in rows]
    oracle_score = [rows[r][1].potential(trees[rows[r][0]].vals[rows[r][4]], scales) for r in range(len(rows))]
    scores = {}
    for name, path in POLICIES:
        if not os.path.exists(path): print("missing", path, flush=True); continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        assert np.allclose(ck["scales"], scales)
        if ck.get("kind") == "qwen":
            from kww.qwenpolicy import QwenPolicy, TextStates
            net = QwenPolicy(ck["path"], ck["lora_r"], ck["lora_alpha"], dev="cuda", grad_ckpt=False)
            net.load_trainable(ck["trainable"]); net.eval(); st = TextStates(trees)
            x0 = [st[i]["x0"] for i in range(len(trees))]
        else:
            net = Policy(ck["d"], ck["layers"]).cuda(); net.load_state_dict(ck["state"]); net.eval()
            x0 = [state_arrays(tr.t["root_mapped"], tr.t["site_ids"], ()) for tr in trees]
        fb = bool(ck["feedback"]); sc = []
        with torch.no_grad():
            for c0 in range(0, len(rows), 64):
                ch = rows[c0:c0 + 64]
                lp = _forward(net, [x0[r[0]] for r in ch], [goal_feats(r[1], trees[r[0]].f0, trees[r[0]].vals[0], scales, mu, sd, 0, fb) for r in ch],
                              [legal_mask_step1(trees[r[0]]) for r in ch], [False] * len(ch), "cuda").exp().cpu().numpy()
                for i, r in enumerate(ch):
                    sc.append(np.array([lp[i][a].sum() for a in r[6]]))
        scores[name] = sc
        print(name, "done", f"{time.time() - t0:.0f}s", flush=True)
        del net; torch.cuda.empty_cache()
    pickle.dump(dict(scale_tg=float(s0), tasks=[dict(parent=int(parents[r[0]]), keep=int(r[1].req[1]), sgn=int(r[2]), m=float(r[3]), kids=r[7], dtg=r[5],
                                                     oracle=np.asarray(oracle_score[k]), scores={n: scores[n][k] for n in scores}) for k, r in enumerate(rows)]),
                open(f"{E}/rank_exp_tg_tasks.pkl", "wb"))
    # ---------------------------------------------------------------- report
    grp = np.array([parents[r[0]] for r in rows])
    def evaluate(succ, score_of):
        top, rnd, au, g = [], [], [], []
        for r, y in enumerate(succ):
            if y.all() or (~y).all(): continue          # uninformative: every measured child succeeds or every one fails
            s = score_of(r); b = np.flatnonzero(s >= s.max() - 1e-12)
            top.append(y[b].mean()); rnd.append(y.mean()); au.append(auroc(s, y)); g.append(grp[r])
        return np.array(top), np.array(rnd), np.array(au), np.array(g)
    def ci(x, g, n=500):
        ug, inv = np.unique(g, return_inverse=True); sums = np.bincount(inv, weights=x); cnt = np.bincount(inv)
        v = [sums[s].sum() / cnt[s].sum() for s in (rng.integers(len(ug), size=len(ug)) for _ in range(n))]
        return np.percentile(v, [2.5, 97.5])
    L = ["# Retrospective test of the editor on measured Tg (PolyInfo, ADEPT release)", "",
         f"{len({r[0] for r in rows})} parents with >= 2 measured children reachable by one legal edit (strict rules, <= 8 sites); 12 benchmark-style "
         f"tasks per parent (Tg+Egc or Tg+Eea; Tg up/down by 1, 2, 3 goal scales of {s0:.1f} K, 2-scale window; kept property in a 4-scale window). "
         "The editor's first-step probabilities rank the measured children; success is judged on the MEASURED Tg change only (the kept property is "
         "unmeasured). Only informative tasks (at least one measured child succeeds and one fails) count. top-1 = success rate of the highest-ranked "
         "measured child; random = expected success of a uniformly random measured child; AUROC = probability that a successful child is ranked above a "
         "failed one. 95% CIs: bootstrap over parents.", ""]
    for crit, succ in (("interval (exact task semantics: measured Tg change inside the shifted window)", succ_int),
                       ("direction (measured Tg change >= m scales in the requested direction)", succ_dir)):
        L += [f"## Success criterion: {crit}", "", "| ranking by | informative tasks | top-1 success [95% CI] | random choice | top-1 minus random [95% CI] | AUROC |", "|---|---|---|---|---|---|"]
        rowsout = [("main oracle (polyBERT) potential", lambda r: oracle_score[r])]
        fams = collections.OrderedDict()
        for name in scores:
            fams.setdefault(name.rsplit(" s", 1)[0], []).append(name)
        for fam, names in fams.items():
            rowsout.append((f"{fam} (mean of {len(names)} seeds' probabilities)", lambda r, names=names: np.mean([scores[n][r] for n in names], 0)))
        for lab, fn in rowsout:
            top, rnd, au, g = evaluate(succ, fn)
            lo, hi = ci(top, g); dlo, dhi = ci(top - rnd, g)
            L.append(f"| {lab} | {len(top)} | {top.mean():.3f} [{lo:.3f},{hi:.3f}] | {rnd.mean():.3f} | {top.mean() - rnd.mean():+.3f} [{dlo:+.3f},{dhi:+.3f}] | {np.nanmean(au):.3f} |")
        L.append("")
    open(OUT_MD, "w").write("\n".join(L) + "\n"); print("\n".join(L)); print("wrote", OUT_MD, f"{time.time() - t0:.0f}s")
