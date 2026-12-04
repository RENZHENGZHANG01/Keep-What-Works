"""Per-molecule DFT table (Boltzmann gap / EA over the <= 4 lowest GFN2-xTB minima, xTB weights) for one DFT root, as json keyed by SMILES.
Same estimator as campaign_analyze.molecule(): ORCA job.out (valid = parse_orca ok), PySCF fallback json (EA offset removed) where ORCA has none.
usage: dump_dft_table.py ROOT [SEED=1001] -> ROOT/dft_table.json  {smiles: {gap, ea, gap_range, n, n_pyscf}}"""
import sys, os, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_orca import parse

KT = 0.0019872043 * 298.15
root = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1001
off_f = f"{root}/pyscf_check/offset.json"
EA_OFF = json.load(open(off_f))["ea_pyscf_minus_orca_ev"] if os.path.exists(off_f) else None      # PySCF fallback only with a measured offset
PY = [f"{root}/pyscf/out"]
out = {}
for p in glob.glob(f"{root}/conf/*_s{seed}.json"):
    c = json.load(open(p)); rs = []; npy = 0
    for d in c["dft_folders"]:
        d = d.replace("\\", "/"); o = f"{d}/job.out"; r = parse(o) if os.path.exists(o) else {"ok": False}
        if not r["ok"] and EA_OFF is not None:
            for q in PY:
                f = f"{q}/{os.path.basename(d.rstrip('/'))}.json"
                if os.path.exists(f):
                    j = json.load(open(f))
                    if j["converged"] and abs(j["ea_ev"] - EA_OFF) <= 4.0:
                        r = dict(ok=True, gap_ev=j["gap_ev"], ea_ev=j["ea_ev"] - EA_OFF); npy += 1
                    break
        rs.append(r)
    ok = np.array([r["ok"] for r in rs], bool)
    if not len(ok) or not ok[0]: continue
    k = np.flatnonzero(ok); xr = np.array(c["dft_rel_kcal"])[k]; w = np.exp(-(xr - xr.min()) / KT); w /= w.sum()
    g = np.array([rs[i]["gap_ev"] for i in k]); e = np.array([rs[i]["ea_ev"] for i in k])
    out[c["smiles"]] = dict(gap=float(w @ g), ea=float(w @ e), gap_range=float(np.ptp(g)) if len(k) > 1 else 0.0, n=int(len(k)), n_pyscf=npy)
json.dump(out, open(f"{root}/dft_table.json", "w"))
print(len(out), "molecules with a valid lowest conformer ->", f"{root}/dft_table.json")
