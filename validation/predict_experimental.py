"""Predictions of the oracles (main PB3, partner TF-A, audit TF-B) for every usable experimental polymer (GPU).
usage: python validation/predict_experimental.py  -> <root>/ext/pred_tgexp.npz (rows aligned with tgexp_canon.parquet, NaN for unusable polymers; arrays (N, 10) in polyOne units; 'props' lists the property order)"""
import sys, os
import numpy as np, pyarrow.parquet as pq, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.oracle import load_oracle
from kww.paths import DATA_ROOT, ORACLE_PB, ORACLE_TFA, ORACLE_TFB

E = f"{DATA_ROOT}/ext"
torch.backends.cuda.matmul.allow_tf32 = True

if __name__ == "__main__":
    kk = pq.read_table(f"{E}/tgexp_canon.parquet", columns=["key"]).column("key").to_pylist()
    ok = [i for i, k in enumerate(kk) if k]
    out = {}
    for name, path in (("pb", ORACLE_PB), ("tfa", ORACLE_TFA), ("tfb", ORACLE_TFB)):
        orc = load_oracle(path, "cuda")
        y = np.full((len(kk), len(orc.props)), np.nan, np.float32)
        with torch.no_grad():
            y[ok] = orc.predict([kk[i] for i in ok])
        out[name] = y; out["props"] = np.array(orc.props)
        print(name, len(ok), "predicted", flush=True)
        del orc; torch.cuda.empty_cache()
    np.savez(f"{E}/pred_tgexp.npz", **out)
