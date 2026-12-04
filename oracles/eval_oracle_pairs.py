"""Static and edit-delta fidelity of an oracle against polyOne labels on held-out in-table edit pairs."""
import sys, os, json
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kww.chem import PROPS
from kww.paths import DATA
from kww.oracle import load_oracle
from kww.tasks import sample_goal, MIDX

path = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else None
dev = sys.argv[3] if len(sys.argv) > 3 else "cuda"
PAIRS = sys.argv[4] if len(sys.argv) > 4 else "table_pairs_full"
rows = pq.read_table(f"{DATA}/rows.parquet", columns=["canon", "fold"] + PROPS).to_pydict()
pairs = pq.read_table(f"{DATA}/{PAIRS}.parquet").to_pydict()
orc = load_oracle(path, dev)
res = {}
SC = np.array([11.9, 0.113, 0.084])  # train-fold robust 1-step delta scales (Tg, Egc, Eea)
for fold in ("val", "test"):
    sel = [k for k in range(len(pairs["parent"])) if pairs["fold"][k] == fold and pairs["child_fold"][k] == fold]
    P = np.array([pairs["parent"][k] for k in sel]); C = np.array([pairs["child"][k] for k in sel])
    uniq = np.unique(np.concatenate([P, C]))
    pos = {u: i for i, u in enumerate(uniq)}
    pred = orc.predict([rows["canon"][u] for u in uniq])
    true = np.stack([np.array(rows[p])[uniq] for p in PROPS], 1)
    pi, ci = np.array([pos[u] for u in P]), np.array([pos[u] for u in C])
    dp, dt = pred[ci] - pred[pi], true[ci] - true[pi]
    r = {"n_pairs": len(sel), "n_struct": len(uniq)}
    for j, p in enumerate(PROPS):
        sd = dt[:, j].std()
        r[p] = dict(static_mae=float(np.abs(pred[:, j] - true[:, j]).mean()),
                    delta_mae=float(np.abs(dp[:, j] - dt[:, j]).mean()), zero_mae=float(np.abs(dt[:, j]).mean()),
                    delta_r2=float(1 - ((dp[:, j] - dt[:, j]) ** 2).sum() / ((dt[:, j] - dt[:, j].mean()) ** 2).sum()),
                    delta_corr=float(np.corrcoef(dp[:, j], dt[:, j])[0, 1]), true_delta_sd=float(sd),
                    sign_acc_big=float((np.sign(dp[:, j]) == np.sign(dt[:, j]))[np.abs(dt[:, j]) > 0.5 * sd].mean()))
    for j, p in enumerate(PROPS[:3]):
        a = np.abs(dt[:, j]) / SC[j]
        r[p]["strata"] = {}
        for name, m in (("lt1s", a < 1), ("1to3s", (a >= 1) & (a < 3)), ("gt3s", a >= 3)):
            if m.sum() > 20:
                r[p]["strata"][name] = dict(n=int(m.sum()), delta_mae=float(np.abs(dp[m, j] - dt[m, j]).mean()),
                                            zero_mae=float(np.abs(dt[m, j]).mean()), sign_acc=float((np.sign(dp[m, j]) == np.sign(dt[m, j])).mean()))
    # goal-level agreement: same goals, success judged by oracle values vs by publisher-label change transported to the oracle parent
    rg = np.random.default_rng(0); n_or = n_both = n_lab = n_tot = 0
    pm, cm = pred[pi][:, MIDX], pred[ci][:, MIDX]; dtm = dt[:, MIDX]
    for tier in (dict(keep_h=2.0, win=2.0), dict(keep_h=1.0, win=1.0)):
        c_or = c_both = c_lab = c_tot = 0
        for n in range(len(sel)):
            for _ in range(5):
                g = sample_goal(pm[n], SC, rg, **tier)
                o = bool(g.ok(cm[n])); l = bool(g.ok(pm[n] + dtm[n]))
                c_or += o; c_lab += l; c_both += o and l; c_tot += 1
        r[f"goal_agree_{tier['keep_h']:.0f}"] = dict(p_oracle_success=c_or / c_tot, p_label_success=c_lab / c_tot,
                                                  precision=c_both / max(c_or, 1), recall=c_both / max(c_lab, 1), n_goals=c_tot)
    print(fold, {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in r.items() if k.startswith("goal_agree")}, flush=True)
    res[fold] = r
    print(fold, r["n_pairs"], "pairs;", " | ".join(f"{p}: dMAE {r[p]['delta_mae']:.3g} (zero {r[p]['zero_mae']:.3g}) R2 {r[p]['delta_r2']:.2f}" for p in PROPS[:4]), flush=True)
for fold in res:
    for p in PROPS[:3]:
        print(fold, p, {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in res[fold][p]["strata"].items()})
if out: json.dump(res, open(out, "w"), indent=1)
