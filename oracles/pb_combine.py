"""Combine head_s*.pt into one oracle checkpoint (arch 'pb'). usage: pb_combine.py OUT seeds..."""
import sys, os, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.paths import POLYBERT_DIR
out = sys.argv[1]; seeds = [int(s) for s in sys.argv[2:]]
HEADS = f"{POLYBERT_DIR}/heads"
cks = [torch.load(f"{HEADS}/head_s{s}.pt", map_location="cpu", weights_only=False) for s in seeds]
c0 = cks[0]
torch.save(dict(arch="pb", props=c0["props"], mean=c0["mean"], std=c0["std"], mu=c0["mu"], sd=c0["sd"], hidden=c0["hidden"], layers=c0["layers"],
                heads=[c["state"] for c in cks], seeds=seeds), out)
print("saved", out, len(cks), "heads")
