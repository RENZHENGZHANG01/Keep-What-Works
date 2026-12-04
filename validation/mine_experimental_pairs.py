"""One-edit pairs among the experimental polymers: polymer j is reachable from polymer i by one legal side-chain fragment edit of the editor (19 fragments, strict rules), both having a measured Tg.
usage: KWW_FRAGSET=19 python validation/mine_experimental_pairs.py [nproc]  -> <root>/ext/pairs_tgexp_strict_d1.parquet"""
import sys, os, time
from multiprocessing import Pool
import pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import DATA_ROOT, LIB
from kww import editor

assert LIB == "19"
E = f"{DATA_ROOT}/ext"
nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 12
T = pq.read_table(f"{E}/tgexp_canon.parquet", columns=["key", "valid_strict", "nsites_strict", "smiles"]).to_pydict()
idx_of = {}
for i, k in enumerate(T["key"]):
    if k: idx_of.setdefault(k, i)


def work(i):
    out = []
    try:
        v = editor.validate_psmiles(T["smiles"][i].replace("[*]", "*"))
        base, sites = editor._inspect_cached(v.mapped_psmiles, v.max_heavy_atoms)
        for site in sites:
            for fid in editor.FRAGMENTS:
                try:
                    cand = editor._graft(base.mol, site, fid)
                except editor.IllegalEditError:
                    continue
                j = idx_of.get(editor._canonical_unmapped(cand))
                if j is not None and j != i:
                    out.append((i, j, f"{site.site_id}|{fid}"))
    except Exception:
        pass
    return out


if __name__ == "__main__":
    todo = [i for i in range(len(T["key"])) if T["valid_strict"][i] and T["nsites_strict"][i] >= 1 and idx_of.get(T["key"][i]) == i]
    t0 = time.time(); res = []
    with Pool(nproc) as p:
        for k, o in enumerate(p.imap_unordered(work, todo, chunksize=8)):
            res += o
    seen, rows = set(), []
    for i, j, ed in res:
        if (i, j) in seen: continue
        seen.add((i, j)); rows.append((i, j, ed))
    cols = list(zip(*rows)) if rows else [[], [], []]
    pq.write_table(pa.table({"i": list(cols[0]), "j": list(cols[1]), "edit": list(cols[2])}), f"{E}/pairs_tgexp_strict_d1.parquet")
    print("parents", len(todo), "pairs", len(rows), f"{time.time() - t0:.0f}s")
