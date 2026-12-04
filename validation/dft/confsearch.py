"""Geometry protocol for one (molecule, seed): capped dimer -> ETKDGv3, 500 conformers -> MMFF94 optimisation -> GFN2-xTB single points on the unique MMFF minima
-> GFN2-xTB optimisation (--opt normal) of the 50 lowest by xTB energy plus the 15 lowest by MMFF -> unique xTB minima -> ORCA job folders
(PBE0-D3BJ/def2-SVPD, neutral + vertical-anion input) for the <= 4 lowest minima within 3 kcal/mol of the lowest.
All xTB scratch lives in a node-local temporary directory; only a small json + multi-frame xyz of the minima are kept.
usage: confsearch.py SMILES_LIST TASK_ID ROOT   (molecule = line TASK_ID // 2, seed = CP_SEEDS[TASK_ID % 2], default 1001,2002; writes ROOT/conf/*.json and the ORCA folders ROOT/orca/*/job.inp)"""
import sys, os, re, json, hashlib, tempfile, subprocess, shutil, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from oligomer import nmer, nmer_zip, bad_stereo, orca_input, XTB

KCAL = 627.5095                     # kcal/mol per hartree
KT = 0.0019872043 * 298.15          # kcal/mol
N_EMBED = int(os.environ.get("CP_N_EMBED", 500))
N_SP_MAX, WIN_SP = int(os.environ.get("CP_N_SP", 300)), 20.0          # xTB single points: unique MMFF minima within 20 kcal/mol (at most 300)
N_OPT_XTB, N_OPT_MMFF = int(os.environ.get("CP_N_OPT", 50)), int(os.environ.get("CP_N_OPT_MMFF", 15))
N_DFT, WIN_DFT = 4, 3.0
NPROC = int(os.environ.get("SLURM_CPUS_PER_TASK", 8))
ENV = dict(os.environ, OMP_NUM_THREADS="1", OMP_STACKSIZE="1G", MKL_NUM_THREADS="1")
RE_E = re.compile(r"TOTAL ENERGY\s+(-?\d+\.\d+)\s+Eh")
PT = Chem.GetPeriodicTable()


def moments(X, w):
    Y = X - (w[:, None] * X).sum(0) / w.sum()
    I = np.eye(3) * (w * (Y ** 2).sum(1)).sum() - np.einsum("i,ij,ik->jk", w, Y, Y)
    return np.sort(np.linalg.eigvalsh(I))


def unique(E, M, e_tol, m_tol=0.01):
    """indices of unique structures, lowest energy first; duplicate = |dE| < e_tol AND all principal moments within m_tol (relative)."""
    keep = []
    for i in np.argsort(E):
        if all(abs(E[i] - E[j]) >= e_tol or np.max(np.abs(M[i] - M[j]) / M[j]) >= m_tol for j in keep):
            keep.append(int(i))
    return keep


def xtb(X, syms, mode):
    d = tempfile.mkdtemp(prefix="cp_xtb_", dir=os.environ.get("TMPDIR", "/tmp"))
    try:
        with open(f"{d}/in.xyz", "w") as f:
            f.write(f"{len(syms)}\n\n" + "\n".join(f"{s} {x:.8f} {y:.8f} {z:.8f}" for s, (x, y, z) in zip(syms, X)) + "\n")
        cmd = [XTB, "in.xyz", "--gfn", "2", "--chrg", "0", "--uhf", "0", "--parallel", "1"] + (["--opt", "normal"] if mode == "opt" else ["--sp"])
        r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=2400 if mode == "opt" else 300, env=ENV)
        e = RE_E.findall(r.stdout)
        if not e: return None, None
        if mode == "sp": return float(e[-1]), None
        if "GEOMETRY OPTIMIZATION CONVERGED" not in r.stdout or not os.path.exists(f"{d}/xtbopt.xyz"): return None, None
        L = open(f"{d}/xtbopt.xyz").read().strip().splitlines()[2:]
        return float(e[-1]), np.array([[float(v) for v in l.split()[1:4]] for l in L])
    except subprocess.TimeoutExpired:
        return None, None
    finally:
        shutil.rmtree(d, ignore_errors=True)


def xyz_str(syms, X):
    return "\n".join(f"{s:2s} {x: .8f} {y: .8f} {z: .8f}" for s, (x, y, z) in zip(syms, X))


if __name__ == "__main__":
    lst, tid, root = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    smiles = [l.strip() for l in open(lst) if l.strip()]
    s, seed = smiles[tid // 2], [int(x) for x in os.environ.get("CP_SEEDS", "1001,2002").split(",")][tid % 2]
    if Chem.GetFormalCharge(Chem.MolFromSmiles(s)):   # ionic repeat unit: a neutral-charge calculation would have the wrong electron count
        print("net formal charge != 0 -> skipped", s); sys.exit(0)
    tag = "cp" + hashlib.sha1(s.encode()).hexdigest()[:10] + f"_s{seed}"
    for sub in ("conf", "orca"): os.makedirs(f"{root}/{sub}", exist_ok=True)
    out = f"{root}/conf/{tag}.json"
    if os.path.exists(out): print("already done", out); sys.exit(0)
    t0 = time.time(); tm = {}
    m = nmer(s, 2)
    if bad_stereo(m): m = nmer_zip(s, 2)   # junction double-bond stereo (16 ROMP polymers); otherwise identical dimers
    syms = [a.GetSymbol() for a in m.GetAtoms()]; w = np.array([a.GetMass() for a in m.GetAtoms()])
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), 1.25 * (PT.GetRcovalent(b.GetBeginAtom().GetAtomicNum()) + PT.GetRcovalent(b.GetEndAtom().GetAtomicNum())))
             for b in m.GetBonds()]
    intact = lambda Y: all(np.linalg.norm(Y[i] - Y[j]) <= t for i, j, t in bonds)
    # 1. ETKDG + MMFF
    ps = AllChem.ETKDGv3(); ps.randomSeed = seed; ps.useRandomCoords = True; ps.pruneRmsThresh = 0.5; ps.numThreads = NPROC
    cids = list(AllChem.EmbedMultipleConfs(m, N_EMBED, ps))
    if len(cids) < 10:
        ps.maxIterations = 2000; cids = list(AllChem.EmbedMultipleConfs(m, N_EMBED, ps))
    assert cids, "embedding failed"
    ff = "mmff" if AllChem.MMFFHasAllMoleculeParams(m) else "uff"
    res = (AllChem.MMFFOptimizeMoleculeConfs if ff == "mmff" else AllChem.UFFOptimizeMoleculeConfs)(m, numThreads=NPROC, maxIters=5000)
    confs = list(m.GetConformers())
    Xs = [np.array(c.GetPositions()) for c in confs]
    Emm = np.array([e for _, e in res]); Mm = np.array([moments(X, w) for X in Xs])
    ok = [i for i in range(len(Xs)) if intact(Xs[i])]
    uq = [ok[k] for k in unique(Emm[ok], Mm[ok], 0.05)]
    uq = [i for i in uq if Emm[i] - Emm[uq[0]] <= WIN_SP][:N_SP_MAX]
    tm["embed_mmff_s"] = time.time() - t0
    # 2. xTB single points on the unique MMFF minima
    with ThreadPoolExecutor(NPROC) as ex:
        Esp = np.array([e if e is not None else np.inf for e, _ in ex.map(lambda i: xtb(Xs[i], syms, "sp"), uq)])
    tm["xtb_sp_s"] = time.time() - t0 - tm["embed_mmff_s"]
    by_sp = [uq[k] for k in np.argsort(Esp) if np.isfinite(Esp[k])][:N_OPT_XTB]
    sel = by_sp + [i for i in uq[:N_OPT_MMFF] if i not in by_sp]
    # 3. xTB optimisation
    t1 = time.time()
    with ThreadPoolExecutor(NPROC) as ex:
        opt = list(ex.map(lambda i: xtb(Xs[i], syms, "opt"), sel))
    tm["xtb_opt_s"] = time.time() - t1
    good = [(e, Y, i) for (e, Y), i in zip(opt, sel) if e is not None and intact(Y)]
    assert good, "no converged xTB optimisation"
    E = np.array([g[0] for g in good]) * KCAL; M = np.array([moments(g[1], w) for g in good])
    u = unique(E, M, 0.1)
    rel = E[u] - E[u[0]]
    pw = np.exp(-rel / KT); pw /= pw.sum()
    pick = [k for k in range(len(u)) if rel[k] <= WIN_DFT][:N_DFT]
    folders = []
    for c, k in enumerate(pick):
        d = f"{root}/orca/{tag}_c{c}"; os.makedirs(d, exist_ok=True)
        open(f"{d}/job.inp", "w").write(orca_input(xyz_str(syms, good[u[k]][1]), 8, 4000, "PBE0", "def2-SVPD"))
        folders.append(d)
    with open(f"{root}/conf/{tag}_minima.xyz", "w") as f:
        for k in range(len(u)):
            f.write(f"{len(syms)}\nrel_kcal={rel[k]:.4f} E_xtb_eh={E[u[k]] / KCAL:.10f} from_conf={good[u[k]][2]}\n{xyz_str(syms, good[u[k]][1])}\n")
    info = dict(smiles=s, seed=seed, tag=tag, natoms=len(syms), ff=ff, n_embedded=len(cids), n_unique_ff=len(uq), n_xtb_sp=int(np.isfinite(Esp).sum()),
                n_xtb_opt=len(sel), n_opt_ok=len(good), n_unique_xtb=len(u), e_min_xtb_eh=float(E[u[0]] / KCAL), rel_kcal=rel.round(4).tolist(),
                boltz_w_all=pw.round(5).tolist(), dft_rel_kcal=[float(rel[k]) for k in pick], dft_folders=folders,
                dft_weight_coverage=float(pw[pick].sum()), best_from=("xtb_sp" if good[u[0]][2] in by_sp else "mmff_only"), times_s=tm,
                wall_s=time.time() - t0)
    json.dump(info, open(out + ".tmp", "w")); os.replace(out + ".tmp", out)
    print(json.dumps({k: v for k, v in info.items() if k not in ("rel_kcal", "boltz_w_all")}))
