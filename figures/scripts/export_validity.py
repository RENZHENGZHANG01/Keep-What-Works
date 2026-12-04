"""Exports the arrays of the validity figure (figures/data/validity_data.npz, validity_data.json) from the external-validation data.
(a) experimental Tg change vs polyBERT-predicted change on the one-edit PolyInfo pairs; (b) sign agreement by size of the predicted change for Tg (experiment) and
for the DFT band gap / electron affinity on the measured one-edit pairs of the DFT campaign."""
import os, sys, json
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kwwenv
from kww.tasks import get_scales
E = f"{kwwenv.ROOT}/ext"
DFT = os.environ.get("KWW_DFT_DIR", f"{E}/dft/campaign_tg")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
if not os.path.isfile(f"{E}/tgexp_canon.parquet") or not os.path.isdir(DFT):
    sys.exit("export_validity.py needs $KWW_DATA_ROOT/ext/{tgexp_canon.parquet,pred_tgexp.npz,pairs_tgexp_strict_d1.parquet} and the DFT campaign folder KWW_DFT_DIR (selection.json, smiles.txt, dft_table.json)")
rng = np.random.default_rng(0)
SC_TG = 15.5673
scales, _, _ = get_scales("pb"); SC = {"Tg": SC_TG, "gap": float(scales[1]), "ea": float(scales[2])}
T = pq.read_table(f"{E}/tgexp_canon.parquet").to_pydict(); PT = np.load(f"{E}/pred_tgexp.npz"); props = list(PT["props"])
tg = np.array(T["tg_exp"], float); pb = PT["pb"]
P = pq.read_table(f"{E}/pairs_tgexp_strict_d1.parquet").to_pydict(); i, j = np.array(P["i"]), np.array(P["j"])
dy = tg[j] - tg[i]; dp = pb[j, props.index("Tg")] - pb[i, props.index("Tg")]; ok = np.isfinite(dy) & np.isfinite(dp)
tg_pairs = dict(dy=dy[ok].astype(np.float32), dp=dp[ok].astype(np.float32), par=i[ok])
print("Tg pairs", ok.sum(), "r", np.corrcoef(dy[ok], dp[ok])[0, 1], "sign", np.mean(np.sign(dy[ok]) == np.sign(dp[ok])))
# DFT pairs
sel = json.load(open(f"{DFT}/selection.json")); rows = sel["rows"]; smiles = [l.strip() for l in open(f"{DFT}/smiles.txt") if l.strip()]
tab = json.load(open(f"{DFT}/dft_table.json")); D = {r: tab[s] for s, r in zip(smiles, rows) if s in tab}
sens = {r for r, m in D.items() if m["gap_range"] > 0.3}; par = set(sel["parents"])
pairs = [(a, b) for a, b in zip(P["i"], P["j"]) if a in par and a in D and b in D]
dft = {}
for k, nm, pk in ((1, "gap", "Egc"), (2, "ea", "Eea")):
    pp = [(a, b) for a, b in pairs if k == 2 or (a not in sens and b not in sens)]
    a_ = np.array([pb[b, props.index(pk)] - pb[a, props.index(pk)] for a, b in pp]); b_ = np.array([D[b][nm] - D[a][nm] for a, b in pp])
    dft[nm] = dict(dp=a_.astype(np.float32), dy=b_.astype(np.float32), par=np.array([a for a, b in pp]))
    print(nm, "pairs", len(pp), "r", round(np.corrcoef(a_, b_)[0, 1], 3), "sign", round(np.mean(np.sign(a_) == np.sign(b_)), 3))
EDGES = [0, 1, 2, 4, 8, 16, 32, np.inf]


def binned(dp, dy, par, scale, nboot=500):
    m = np.abs(dp) / scale; agree = (np.sign(dp) == np.sign(dy)).astype(float)
    ug, inv = np.unique(par, return_inverse=True); out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        s = (m >= lo) & (m < hi)
        if s.sum() < 50: continue
        sums = np.bincount(inv[s], weights=agree[s], minlength=len(ug)); cnt = np.bincount(inv[s], minlength=len(ug)).astype(float)
        est = [sums[x].sum() / cnt[x].sum() for x in (rng.integers(len(ug), size=len(ug)) for _ in range(nboot)) if cnt[x].sum() > 0]
        out.append(dict(lo=lo, hi=None if hi == np.inf else hi, n=int(s.sum()), mean=float(agree[s].mean()), ci=[float(v) for v in np.percentile(est, [2.5, 97.5])]))
    return out


bins = {"Tg": binned(dp[ok], dy[ok], i[ok], SC["Tg"]), "gap": binned(dft["gap"]["dp"], dft["gap"]["dy"], dft["gap"]["par"], SC["gap"]),
        "ea": binned(dft["ea"]["dp"], dft["ea"]["dy"], dft["ea"]["par"], SC["ea"])}
rank = [  # results_ext_editor_rank.md, success criterion "direction" (10,162 informative tasks): top-1 success [95% CI]
    dict(name="Random child", v=0.444, ci=[None, None]),
    dict(name="Graph editor, SFT", v=0.546, ci=[0.529, 0.561]), dict(name="Graph editor, two-oracle RL", v=0.569, ci=[0.555, 0.585]),
    dict(name="Oracle ranking, all\nchildren queried", v=0.583, ci=[0.570, 0.595]),
    dict(name="Qwen3-1.7B editor, SFT", v=0.632, ci=[0.618, 0.647]), dict(name="Qwen3-1.7B editor, two-oracle RL", v=0.643, ci=[0.629, 0.657])]
np.savez_compressed(f"{OUT}/validity_data.npz", tg_dy=tg_pairs["dy"], tg_dp=tg_pairs["dp"])
json.dump(dict(scales=SC, bins=bins, rank=rank, n_tg=int(ok.sum()), r_tg=float(np.corrcoef(dy[ok], dp[ok])[0, 1]), sign_tg=float(np.mean(np.sign(dy[ok]) == np.sign(dp[ok]))),
               dft={k: dict(n=len(v["dp"]), r=float(np.corrcoef(v["dp"], v["dy"])[0, 1]), sign=float(np.mean(np.sign(v["dp"]) == np.sign(v["dy"])))) for k, v in dft.items()}),
          open(f"{OUT}/validity_data.json", "w"), indent=1)
for k, v in bins.items(): print(k, [(b["lo"], b["n"], round(b["mean"], 3)) for b in v])
