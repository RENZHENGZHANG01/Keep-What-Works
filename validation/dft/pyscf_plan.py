"""Plan the PySCF fallback run for ORCA folders that have no usable result yet.
Size classes by atom count (class A <= NMAX_A atoms, class B larger). Folders are ordered by (conformer index, atoms) so the lowest conformers of
all molecules come first; chunks of ~CHUNK_H estimated 8-core hours each; one array task = one chunk (idempotent, results in ROOT/pyscf/out).
usage: pyscf_plan.py ROOT [NMAX_A=80] [CHUNK_H=1.5]  -> ROOT/pyscf/list_{A,B}.txt (folders), chunks_{A,B}.txt (lines of list indices), prints totals"""
import sys, os, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from parse_orca import parse
root = sys.argv[1]; NMAX_A = int(sys.argv[2]) if len(sys.argv) > 2 else 80; CHUNK_H = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
os.makedirs(f"{root}/pyscf/out", exist_ok=True)
cost = lambda n: max(0.03, 0.4 * (n / 60.0) ** 2.5)          # PySCF 8-core hours, fitted on the 14 cross-check molecules (14-70 atoms)
todo = []
for d in sorted(glob.glob(f"{root}/orca/*/")):
    d = d.rstrip("/"); name = os.path.basename(d)
    if os.path.exists(f"{root}/pyscf/out/{name}.json"): continue
    o = f"{d}/job.out"
    if os.path.exists(o) and parse(o).get("ok"): continue
    n = len(open(f"{d}/job.inp").read().split("* xyz 0 1\n")[1].split("\n*")[0].strip().splitlines())
    todo.append((int(name.rsplit("_c", 1)[1]), n, d))
todo.sort()
for cls, sel in (("A", [t for t in todo if t[1] <= NMAX_A]), ("B", [t for t in todo if t[1] > NMAX_A])):
    open(f"{root}/pyscf/list_{cls}.txt", "w").write("\n".join(t[2] for t in sel) + "\n")
    chunks, cur, h = [], [], 0.0
    for i, t in enumerate(sel):
        cur.append(i); h += cost(t[1])
        if h >= CHUNK_H: chunks.append(cur); cur, h = [], 0.0
    if cur: chunks.append(cur)
    open(f"{root}/pyscf/chunks_{cls}.txt", "w").write("\n".join(" ".join(map(str, c)) for c in chunks) + "\n")
    print(f"class {cls}: {len(sel)} folders, est {sum(cost(t[1]) for t in sel):.0f} 8-core hours, {len(chunks)} chunks; atoms median {sel[len(sel) // 2][1] if sel else 0}")
