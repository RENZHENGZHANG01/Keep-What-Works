"""Compare PySCF (open-source) vs ORCA gap/EA on the cross-check molecules and write CHECK_DIR/offset.json (mean EA difference, removed from the PySCF fallback values). usage: pyscf_compare.py CHECK_DIR"""
import sys, os, glob, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_orca import parse
rows = []
for p in sorted(glob.glob(sys.argv[1] + "/out/*.json")):
    r = json.load(open(p)); o = parse(r["folder"] + "/job.out")
    rows.append((r["natoms"], o["gap_ev"], r["gap_ev"], o["ea_ev"], r["ea_ev"], o["wall_s"], r["t_neutral_s"] + r["t_anion_s"], r["converged"]))
rows.sort()
print(" natoms | gap ORCA  PySCF  diff | EA ORCA  PySCF  diff | ORCA 8-core h | PySCF 8-core h | conv")
for n, go, gp, eo, ep, wo, wp, c in rows:
    print(f"{n:6d} | {go:7.3f} {gp:7.3f} {gp - go:+.3f} | {eo:+7.3f} {ep:+7.3f} {ep - eo:+.3f} | {sum(wo) / 3600:5.2f} | {wp / 3600:5.2f} | {c}")
a = np.array([[r[1], r[2], r[3], r[4]] for r in rows]); dg, de = a[:, 1] - a[:, 0], a[:, 3] - a[:, 2]
print(f"n={len(rows)} | gap diff mean {dg.mean():+.3f} SD {dg.std(ddof=1):.3f} max|.| {np.abs(dg).max():.3f} | EA diff mean {de.mean():+.3f} SD {de.std(ddof=1):.3f} max|.| {np.abs(de).max():.3f} eV")
json.dump(dict(ea_pyscf_minus_orca_ev=round(float(de.mean()), 3), n_molecules=len(rows), gap_diff_mean_ev=round(float(dg.mean()), 3), gap_diff_sd_ev=round(float(dg.std(ddof=1)), 3),
               ea_diff_sd_ev=round(float(de.std(ddof=1)), 3)), open(sys.argv[1] + "/offset.json", "w"))
