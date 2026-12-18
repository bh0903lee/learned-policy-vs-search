from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent; R = HERE/"results"
BANDS = ["u1.0","u0.8","u0.6","u0.5","u0.45","u0.4","u0.35","u0.3","u0.25","u0.2","u0.15","u0.1"]


def cost_table(K=6):
    dec = pd.read_csv(R/"exp_d5_6_wide12_cost_decomp.csv").set_index("primitive")["ms_median"]
    traj = pd.read_csv(R/"exp_d5_6_wide12_cost_traj.csv")
    tj = traj.groupby("method")[["ms_per_decision","s_per_target","sat_rate"]].mean()
    res = float(dec.get("residuals (greedy/cand)", 111.5))
    feat_f = float(dec.get("node_features fiedler", 15.8)); feat_n = float(dec.get("node_features none", 3.2))
    gnn = float(dec.get("value score (feat+GNN)/cand", 15.4))
    rows = []
    for m in ["random","greedy","value","beam"]:
        if m in tj.index:
            rows.append(dict(method=m, kind="measured", uses_true_residual=("Y" if m in ("greedy","value") else "N/partial"),
                             ms_per_cand=round(res if m in ("greedy","value") else np.nan,1),
                             ms_per_decision=round(float(tj.loc[m,"ms_per_decision"]),0),
                             s_per_target=round(float(tj.loc[m,"s_per_target"]),1)))
    rf_cand = feat_f + gnn
    rows.append(dict(method="residual-free learned (bc, scst)", kind="estimated (decomposition)", uses_true_residual="N",
                     ms_per_cand=round(rf_cand,1), ms_per_decision=round(K*rf_cand,0),
                     s_per_target=np.nan))
    df = pd.DataFrame(rows)
    return df, dict(res=res, feat_f=feat_f, feat_n=feat_n, gnn=gnn, K=K)


def band_recovery():
    d = pd.read_csv(R/"exp_d5_13_uni_raw.csv")
    piv = d.pivot_table(index="band", columns="method", values="sat_rate").reindex(BANDS)
    out = {}
    methods = ["value_none","value_fiedler","bc","beam"]
    rec = pd.DataFrame(index=BANDS)
    for m in methods:
        if m not in piv.columns: continue
        gap = piv["greedy"] - piv["random"]
        r = (piv[m] - piv["random"]) / gap.replace(0, np.nan)
        rec[m] = (100*r).round(1)
    return piv, rec


def main():
    ctab, info = cost_table()
    piv, rec = band_recovery()
    rec.to_csv(R/"exp_d5_29_recovery.csv")
    gap = piv["greedy"] - piv["random"]; mask = gap >= 10
    avg = {m: round(float(rec.loc[mask, m].mean()),1) for m in rec.columns}
    u04 = {m: rec.loc["u0.4", m] for m in rec.columns}
    print("(A) cost table:"); print(ctab.to_string(index=False))
    print(f"\n(B) band-avg recovery (gap≥10 bands): {avg}")
    print(f"    u0.4 recovery: {u04}")


if __name__ == "__main__":
    main()
