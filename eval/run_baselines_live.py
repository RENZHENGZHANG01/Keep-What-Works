"""Search baselines on the live environment with an edit cap K (2, 3 or n_sites): random, genetic algorithm (GA), Bayesian optimisation (BO); same query accounting, oracles and
traces as the live editors (run to B_max queries, no early stop). One task = one worker call (CPU oracle: PB3 + audit TF-B).
random: uniform over legal edit sets with <= K edits (edit-set count weights C(s,j)*N_FRAG^j; intermediate steps fully validated, the last step may be terminal).
ga: genome = edit set; mutation = change fragment / move site / add or drop an edit (add only below K); hyper-parameters from the --hp_json file.
bo: probability-of-success GP on site/fragment-count features of edit sets, acquisition maximised over a pool of 2,000 random edit sets + 100 mutations of each of the 3 best queried.
usage: run_baselines_live.py METHOD K [--B 50] [--limit N] [--workers 14] [--out DIR] [--hp_json FILE] [--out_name baselines]
hyper-parameters: configs/baseline_hp_k23_lib{19,40}.json (default, K=2,3) and configs/baseline_hp_kn_lib{19,40}.json (K=n)"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, sys, time, pickle, itertools
from math import comb
import multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from live_common import BUD, LIB, OUT_ROOT, load_lt, success_curve, task_success

from kww.editor import FRAGMENTS
N_FRAG = len(FRAGMENTS)
import json
CONFIGS = os.path.join(os.path.dirname(HERE), "configs")
_hp = json.load(open(os.environ.get("KWW_HP_JSON") or f"{CONFIGS}/baseline_hp_k23_lib{LIB}.json"))   # KWW_HP_JSON / --hp_json overrides
HP_BO = _hp["bo_ps"]
HP_GA = _hp["ga"]
_G = {}


def _init():
    from kww.live import OracleCPU
    _G["orc"] = OracleCPU("cpu")


def apply_set(env, edits):
    """apply an edit set (tuple of (site, frag)) from the root; try a few orders; intermediate nodes must be extendable, the last may be terminal."""
    edits = list(edits)
    perms = list(itertools.permutations(range(len(edits)))) if len(edits) <= 3 else [tuple(range(len(edits))), tuple(reversed(range(len(edits))))]
    for perm in perms[:6]:
        node = env.root_node; ok = True
        for k, q in enumerate(perm):
            if k > 0 and not env.can_extend(node):
                ok = False; break
            node = env.apply(node, edits[q][0], edits[q][1])
            if node is None:
                ok = False; break
        if ok and node is not None:
            return node
    return None


def query(env, node):
    if node is None or node.psmiles in env.vals or node.psmiles == env.root:
        return False
    pb, tb = _G["orc"].score([node.psmiles])[0]
    return env.record(node, pb, tb)


def sample_set(env, rng, p_depth):
    s = env.n_sites
    j = int(rng.choice(np.arange(1, len(p_depth) + 1), p=p_depth))
    sites = rng.choice(s, j, replace=False); frags = rng.integers(N_FRAG, size=j)
    return tuple(sorted((int(a), int(b)) for a, b in zip(sites, frags)))


def depth_probs(env):
    w = np.array([comb(env.n_sites, j) * N_FRAG ** j for j in range(1, env.K + 1)], float)
    return w / w.sum()


def run_random(env, g, scales, rng, B):
    pd = depth_probs(env); tries = 0
    while env.n_queries < B and tries < 3000:
        tries += 1
        query(env, apply_set(env, sample_set(env, rng, pd)))


def mutate(env, ed, rng):
    ed = list(ed); s = env.n_sites; r = rng.random()
    if r < 0.45 and ed:
        i = int(rng.integers(len(ed))); ed[i] = (ed[i][0], int(rng.integers(N_FRAG)))
    elif r < 0.7 and ed:
        i = int(rng.integers(len(ed))); free = [x for x in range(s) if x not in {a for a, _ in ed}]
        if free: ed[i] = (int(rng.choice(free)), ed[i][1])
    else:
        can_add = len(ed) < env.K and len(ed) < s; can_drop = len(ed) > 1
        if can_add and (not can_drop or rng.random() < 0.5):
            free = [x for x in range(s) if x not in {a for a, _ in ed}]
            ed.append((int(rng.choice(free)), int(rng.integers(N_FRAG))))
        elif can_drop:
            ed.pop(int(rng.integers(len(ed))))
    return tuple(sorted(ed))


def run_ga(env, g, scales, rng, B):
    pot = lambda n: float(g.potential(env.vals[n.psmiles][0], scales))
    pd = depth_probs(env)
    def rand_new():
        for _ in range(200):
            n = apply_set(env, sample_set(env, rng, pd));
            if n is not None and n.psmiles not in env.vals: return n
        return None
    pop = []
    for _ in range(HP_GA["P"]):
        two = rng.random() < HP_GA["p_two"] and env.K >= 2 and env.n_sites >= 2
        ed = sample_set(env, rng, np.array([0.0, 1.0] + [0.0] * (env.K - 2)) if (two and env.K >= 2) else np.array([1.0] + [0.0] * (env.K - 1)))
        n = apply_set(env, ed)
        if n is None or n.psmiles in env.vals: n = rand_new()
        if n is None: continue
        query(env, n); pop.append(n)
        if env.n_queries >= B: return
    stall = 0
    while env.n_queries < B and pop and stall < 400:
        stall += 1; child = None
        for _ in range(30):
            if len(pop) > 1:
                a, b = (max(rng.choice(len(pop), 2, replace=False), key=lambda i: pot(pop[i])) for _ in range(2))
            else:
                a = b = 0
            ed = pop[a].edits
            if rng.random() < HP_GA["p_mut"]: ed = mutate(env, ed, rng)
            n = apply_set(env, ed)
            if n is not None and n.psmiles not in env.vals and n.psmiles != env.root:
                child = n; break
        if child is None: child = rand_new()
        if child is None: break
        if query(env, child): stall = 0
        pop.append(child); pop = sorted({p.psmiles: p for p in pop}.values(), key=lambda n: -pot(n))[:HP_GA["P"]]


def feats(edits_list, S):
    xs = np.zeros((len(edits_list), S * N_FRAG), np.float32); xf = np.zeros((len(edits_list), N_FRAG), np.float32)
    for r, ed in enumerate(edits_list):
        for s, f in ed:
            xs[r, s * N_FRAG + f] = 1.0; xf[r, f] += 1.0
    return xs, xf


def kern(a, b, hp):
    (sa, fa), (sb, fb) = a, b
    ds = sa.sum(1)[:, None] + sb.sum(1)[None, :] - 2 * sa @ sb.T
    df = np.maximum((fa ** 2).sum(1)[:, None] + (fb ** 2).sum(1)[None, :] - 2 * fa @ fb.T, 0)
    return hp["w1"] * np.exp(-ds / hp["l1"]) + hp["w2"] * np.exp(-df / hp["l2"])


def run_bo(env, g, scales, rng, B, hp=HP_BO):
    from scipy.special import ndtr
    req = list(g.req); f0 = None
    pd = depth_probs(env); S = env.n_sites
    obs_nodes = []; obs_x = []
    def add_obs(n):
        obs_nodes.append(n)
    for _ in range(hp["n0"]):
        for _t in range(200):
            n = apply_set(env, sample_set(env, rng, pd))
            if n is not None and n.psmiles not in env.vals: break
        else: n = None
        if n is None: return
        query(env, n); add_obs(n)
        if env.n_queries >= B: return
    parent_vals = env.f0
    fails = 0
    while env.n_queries < B and fails < 60:
        pool = {sample_set(env, rng, pd) for _ in range(2000)}
        order = sorted(obs_nodes, key=lambda n: -float(g.potential(env.vals[n.psmiles][0], scales)))[:3]
        for n in order:
            for _ in range(100): pool.add(mutate(env, n.edits, rng))
        done_sets = {n.edits for n in obs_nodes}
        pool = [e for e in pool if e and e not in done_sets]
        if not pool: break
        oe = [n.edits for n in obs_nodes]
        Xo = feats(oe, S); Xc = feats(pool, S)
        y = np.stack([(env.vals[n.psmiles][0][req] - parent_vals[req]) / scales[req] for n in obs_nodes])
        Koo = kern(Xo, Xo, hp) + hp["noise"] * np.eye(len(oe)); L = np.linalg.cholesky(Koo.astype(np.float64))
        Kco = kern(Xc, Xo, hp).astype(np.float64)
        A = np.linalg.solve(L, y); mu = Kco @ np.linalg.solve(L.T, A)
        V = np.linalg.solve(L, Kco.T); var = np.maximum(hp["w1"] + hp["w2"] - (V ** 2).sum(0), 1e-9)
        sig = np.sqrt(var * hp["sf2"])[:, None]
        lo = (g.lo[req] - parent_vals[req]) / scales[req]; hi = (g.hi[req] - parent_vals[req]) / scales[req]
        p = np.prod(ndtr((hi - mu) / sig) - ndtr((lo - mu) / sig), axis=1) + 1e-9 * rng.random(len(pool))
        chosen = None
        for k in np.argsort(-p)[:40]:
            n = apply_set(env, pool[int(k)])
            if n is not None and n.psmiles not in env.vals and n.psmiles != env.root:
                chosen = n; break
        if chosen is None:
            fails += 1; continue
        query(env, chosen); add_obs(chosen)


def task_job(a):
    method, K, B, j, i, t, goal, scales, f0, seed = a
    from kww.live import LiveEnv
    env = LiveEnv(t, K); env.f0 = f0
    rng = np.random.default_rng((seed + 7) * 1_000_003 + j)
    {"random": run_random, "ga": run_ga, "bo": run_bo}[method](env, goal, scales, rng, B)
    return dict(j=j, i=i, n_sites=env.n_sites, nq=env.n_queries,
                trace=[dict(edits=q["edits"], pb=q["pb"], tfb=q["tfb"], node=q["node"]) for q in env.trace])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("method", choices=["random", "ga", "bo"]); ap.add_argument("K"); ap.add_argument("--B", type=int, default=50)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=14); ap.add_argument("--out", default=OUT_ROOT)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hp_json", default=""); ap.add_argument("--out_name", default="baselines")
    args = ap.parse_args()
    if args.hp_json:
        os.environ["KWW_HP_JSON"] = args.hp_json            # inherited by the spawned workers, which re-import this module
        HP_BO.clear(); HP_BO.update(json.load(open(args.hp_json))["bo_ps"]); HP_GA.clear(); HP_GA.update(json.load(open(args.hp_json))["ga"])
    K = None if args.K == "n" else int(args.K)
    tag = f"{args.method}_K{args.K}_s{args.seed}"
    os.makedirs(f"{args.out}/{args.out_name}", exist_ok=True)
    out_file = f"{args.out}/{args.out_name}/{tag}.pkl"
    if os.path.exists(out_file): print("already done", out_file); sys.exit(0)
    trees, scales, lt, aud = load_lt(args.limit)
    jobs = []
    for j, i, g in lt:
        tr = trees[i]
        t = {k: tr.t[k] for k in ("site_ids", "parent", "root_mapped")}
        jobs.append((args.method, K, args.B, j, i, t, g, scales, tr.f0, args.seed))
    print(f"{tag}: {len(jobs)} tasks", flush=True)
    part = out_file + ".part"; results = pickle.load(open(part, "rb")) if os.path.exists(part) else []
    done = {r["j"] for r in results}
    todo = [a for a in jobs if a[3] not in done]
    t0 = time.time()
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, initializer=_init, maxtasksperchild=500) as pool:
        for n, r in enumerate(pool.imap_unordered(task_job, todo, chunksize=4)):
            results.append(r)
            if (n + 1) % 200 == 0:
                pickle.dump(results, open(part + ".tmp", "wb")); os.replace(part + ".tmp", part)
                print(f"{len(results)}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    results.sort(key=lambda r: r["j"])
    gmap = {j: (i, g) for j, i, g in lt}
    nm = np.array([task_success(r["trace"], gmap[r["j"]][1], trees[gmap[r["j"]][0]].f0, aud[gmap[r["j"]][0]])[0] for r in results])
    print("success@", dict(zip(BUD, np.round(success_curve(nm), 3))))
    pickle.dump(dict(tag=tag, args=vars(args), results=results), open(out_file + ".tmp", "wb")); os.replace(out_file + ".tmp", out_file)
    print("saved", out_file)
