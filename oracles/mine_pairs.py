"""One-edit (parent, child) pairs in which both structures are polyOne rows (labels known); parents from the val and test folds. Run with KWW_FRAGSET=19.
usage: mine_pairs.py [nproc=24]  -> DATA/table_pairs_full.parquet"""
import sys, os, random, collections, time
from multiprocessing import Pool
import pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import DATA
from kww.chem import expand
from kww.editor import validate_psmiles

tb = pq.read_table(f"{DATA}/rows.parquet", columns=["gid", "canon", "fold", "valid", "n_sites", "gcore"]).to_pydict()
canon = tb["canon"]
row_of = {s: i for i, s in enumerate(canon)}


def work(i):
    try:
        v = validate_psmiles(canon[i])
        out = []
        for r in expand(v):
            j = row_of.get(r.psmiles)
            if j is not None and j != i:
                out.append((i, j, r.action.id))
        return out
    except Exception:
        return []


if __name__ == "__main__":
    rng = random.Random(0)
    parents = []
    for fold in ("val", "test"):
        by_g = collections.defaultdict(list)
        for i in range(len(canon)):
            if tb["fold"][i] == fold and tb["valid"][i] and 1 <= tb["n_sites"][i] <= 8:
                by_g[tb["gcore"][i]].append(i)
        pool = []
        for g, rows in by_g.items():
            rng.shuffle(rows); pool += rows
        rng.shuffle(pool); parents += pool
        print(fold, "groups", len(by_g), "parents", len(pool), flush=True)
    t = time.time(); res = []
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 24) as p:
        for k, o in enumerate(p.imap_unordered(work, parents, chunksize=64)):
            res += o
            if k % 10000 == 0: print(k, len(res), f"{time.time()-t:.0f}s", flush=True)
    cols = dict(parent=[r[0] for r in res], child=[r[1] for r in res], action=[r[2] for r in res])
    cols["fold"] = [tb["fold"][r[0]] for r in res]
    cols["child_fold"] = [tb["fold"][r[1]] for r in res]
    pq.write_table(pa.table(cols), f"{DATA}/table_pairs_full.parquet")
    print("pairs", len(res), collections.Counter(cols["fold"]), flush=True)
