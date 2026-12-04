"""Build exhaustive <=2-edit trees for a list of parents (CPU, multiprocessing); writes pickled shards."""
import sys, os, pickle, time
from multiprocessing import Pool
import pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import DATA
from kww.tree import build_tree

split, nproc = sys.argv[1], int(sys.argv[2])
lo, hi = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, None)
P = pq.read_table(f"{DATA}/parents_{split}.parquet").to_pydict()
hi = hi or len(P["canon"])
os.makedirs(f"{DATA}/trees", exist_ok=True)


def work(i):
    t = time.time()
    try:
        T = build_tree(P["canon"][i])
    except Exception as e:
        return i, None, str(e)
    T["gid"], T["gcore"], T["pidx"], T["secs"] = P["gid"][i], P["gcore"][i], i, time.time() - t
    return i, T, None


if __name__ == "__main__":
    SH = 250
    t0 = time.time()
    for s in range(lo, hi, SH):
        out = f"{DATA}/trees/{split}_{s:06d}.pkl"
        if os.path.exists(out):
            continue
        ids = list(range(s, min(s + SH, hi)))
        with Pool(nproc) as pool:
            res = pool.map(work, ids, chunksize=2)
        trees = [r[1] for r in res if r[1] is not None]
        fails = [(r[0], r[2]) for r in res if r[1] is None]
        with open(out + ".tmp", "wb") as f:
            pickle.dump(trees, f)
        os.replace(out + ".tmp", out)
        print(f"{split} shard {s}: {len(trees)} trees, {len(fails)} fails, mean secs {sum(t['secs'] for t in trees)/max(1,len(trees)):.1f}, "
              f"mean traj2 {sum(len(t['t2_node']) for t in trees)/max(1,len(trees)):.0f}, elapsed {time.time()-t0:.0f}s", flush=True)
