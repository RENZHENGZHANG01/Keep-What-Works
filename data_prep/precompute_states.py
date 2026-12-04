"""Featurise parent + all depth-1 child states of each tree shard (CPU)."""
import sys, os, glob, pickle, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import DATA
from kww.policy import tree_states

split, nproc = sys.argv[1], int(sys.argv[2])


def work(path):
    out = path.replace("/trees/", "/states/")
    if os.path.exists(out):
        return path, 0
    trees = pickle.load(open(path, "rb"))
    st = [tree_states(t) for t in trees]
    with open(out + ".tmp", "wb") as f:
        pickle.dump(st, f)
    os.replace(out + ".tmp", out)
    return path, len(st)


if __name__ == "__main__":
    os.makedirs(f"{DATA}/states", exist_ok=True)
    files = sorted(glob.glob(f"{DATA}/trees/{split}_*.pkl"))
    t0 = time.time()
    with Pool(nproc) as p:
        for path, n in p.imap_unordered(work, files):
            print(os.path.basename(path), n, f"{time.time()-t0:.0f}s", flush=True)
