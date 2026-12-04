"""Open-source cross-check of the ORCA gap / vertical-EA calculation: same geometry (read from the ORCA job.inp), PBE0 / def2-SVPD, density-fitted
J and K (PySCF) instead of ORCA's RIJCOSX; neutral closed shell (HOMO/LUMO) and anion doublet at the neutral geometry. D3(BJ) is omitted on
purpose: it depends only on the geometry, so it cancels exactly in the vertical EA and does not enter the orbital energies.
usage: pyscf_gapea.py FOLDER_LIST TASK_ID OUT_DIR   (one folder per task; writes OUT_DIR/<folder name>.json; skips finished ones)"""
import sys, os, json, time
import numpy as np
from pyscf import gto, dft, lib

HA2EV = 27.211386245988
lst, tid, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
folder = [l.strip() for l in open(lst) if l.strip()][tid]
name = os.path.basename(folder.rstrip("/")); os.makedirs(out, exist_ok=True); dst = f"{out}/{name}.json"
if os.path.exists(dst): print("done already", dst); sys.exit(0)
lib.num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
txt = open(f"{folder}/job.inp").read().split("* xyz 0 1\n")[1].split("\n*")[0].strip().splitlines()
atoms = [(l.split()[0], tuple(float(v) for v in l.split()[1:4])) for l in txt]
t0 = time.time()


def run(charge, spin):
    mol = gto.M(atom=atoms, basis="def2-svpd", charge=charge, spin=spin, verbose=0, max_memory=int(os.environ.get("PY_MEM_MB", 28000)))
    mf = (dft.RKS if spin == 0 else dft.UKS)(mol).density_fit(auxbasis="def2-universal-jkfit")
    mf.xc = "pbe0"; mf.grids.level = 3; mf.conv_tol = 1e-8; mf.max_cycle = 300
    chk = f"{out}/chk/{name}_{'n' if charge == 0 else 'a'}.chk"; os.makedirs(f"{out}/chk", exist_ok=True)   # SCF restart after a preemption (cpu_lowest)
    mf.chkfile = chk
    if os.path.exists(chk): mf.init_guess = "chkfile"
    e = mf.kernel()
    for attempt in range(2):
        if mf.converged: break
        mf.level_shift = 0.3 if attempt == 0 else 0.5; mf.damp = 0.3
        e = mf.kernel(dm0=mf.make_rdm1())
    return mf, e, mol.nao


mf0, e0, nao = run(0, 0)
nocc = int(np.sum(mf0.mo_occ > 0.5)); homo, lumo = mf0.mo_energy[nocc - 1] * HA2EV, mf0.mo_energy[nocc] * HA2EV
t1 = time.time()
mf1, e1, _ = run(-1, 1)
res = dict(folder=folder, nao=nao, natoms=len(atoms), gap_ev=float(lumo - homo), homo_ev=float(homo), lumo_ev=float(lumo), ea_ev=float((e0 - e1) * HA2EV),
           E_neutral_eh=float(e0), E_anion_eh=float(e1), converged=bool(mf0.converged and mf1.converged), t_neutral_s=t1 - t0, t_anion_s=time.time() - t1)
json.dump(res, open(dst + ".tmp", "w")); os.replace(dst + ".tmp", dst); print(json.dumps(res))
