"""Experimental glass transitions for validation: PolyInfo (ADEPT release, TG_EXP.csv). Every polymer is canonicalised with the editor's rules (strict ring policy).
Run with KWW_FRAGSET=19 (as all validation scripts: the pairs are defined by the 19-fragment grammar).
usage: prep_experimental_tg.py [nproc]   (reads <root>/ext/TG_EXP.csv: header row, then SMILES and Tg in K)  -> <root>/ext/tgexp_canon.parquet"""
import sys, os, csv
from multiprocessing import Pool
import pyarrow as pa, pyarrow.parquet as pq
from rdkit import Chem, RDLogger
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import DATA_ROOT
RDLogger.DisableLog("rdApp.*")
E = f"{DATA_ROOT}/ext"


def key(smi):
    """RDKit canonical isomeric SMILES of a star-polymer SMILES (= editor._canonical_unmapped of the same molecule); '' if unusable."""
    m = Chem.MolFromSmiles(smi.replace("[*]", "*"))
    if m is None or sum(a.GetAtomicNum() == 0 for a in m.GetAtoms()) != 2:
        return ""
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=True)


def check(smi):
    """key + editor validity / number of sites under the strict ring policy."""
    from kww import editor
    out = {"key": key(smi), "canon_editor": ""}
    try:
        v = editor.validate_psmiles(smi.replace("[*]", "*"))
        out["valid_strict"], out["nsites_strict"], out["canon_editor"] = True, len(v.site_ids), v.psmiles
    except editor.PSmilesEditError:
        out["valid_strict"], out["nsites_strict"] = False, 0
    return out


if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    R = list(csv.reader(open(f"{E}/TG_EXP.csv", encoding="utf-8-sig")))[1:]
    smi, tg = [r[0] for r in R], [float(r[1]) for r in R]
    with Pool(nproc) as pool:
        chk = pool.map(check, smi, chunksize=64)
    cols = {k: [c[k] for c in chk] for k in chk[0]}
    pq.write_table(pa.table(dict(cols, smiles=smi, tg_exp=tg)), f"{E}/tgexp_canon.parquet")
    print("rows", len(smi), "| usable", sum(1 for c in chk if c["key"]), "| editor-valid", sum(c["valid_strict"] for c in chk))
