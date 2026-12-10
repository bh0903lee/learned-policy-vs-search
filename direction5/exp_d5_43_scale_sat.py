"""
exp_d5_43_scale_sat.py — ★스케일링 곡선에 (2-1) 만족률 + (2-3) 더 큰 모델·긴 에폭 추가.

exp_d5_26/32는 R²(회귀 품질)만 쟀고 **만족률(정책으로서 성능)**은 안 쟀으며 체크포인트도 없음. 또 3.8M까지만.
이 실험은:
  (2-1) 학습한 GPS 스코어러를 **정책으로 롤아웃**(매 스텝 예측-최대개선 후보 선택, 참-평가 없이 선택) → band 만족률.
        비교: random(무작위 후보)·true-greedy(참 최선, k 참-평가/스텝). 스코어러≈random이면 무용, →greedy면 amortize.
  (2-3) 사이즈를 small∼**xxxlarge(∼15M)**까지 + **긴 에폭**으로 → "파라미터 더 늘리면·더 훈련하면 곡선 좋아지나".

재사용: exp_d5_26.{GPSScorer, collect_pairs, _state_feats, get_band, KPE} + d4_tightband(random/greedy 만족률).
산출: exp_d5_43_scale_sat.csv + 13_스케일_만족률_0718.md.
Usage:
    python exp_d5_43_scale_sat.py --smoke
    python exp_d5_43_scale_sat.py --sizes small,med,large,xlarge,xxlarge --n-states 1200 --epochs 1500 --tag scalesat
"""
import argparse, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, torch, torch.nn.functional as F, random as _r
import exp30_ablation as base, d0_common as d0
import exp37_random300_learned_vs_fixed as e37
import d4_tightband as TB
import exp_d5_26_scaling as E26
import exp_d5_1_beam as B
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-43")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True); DEV = E26.DEV
# ★더 큰 사이즈 추가(2-3): (n_layers, hidden). params ∝ layers×hidden²
E26.SIZES.update({"xlarge": (8, 384), "xxlarge": (10, 512), "xxxlarge": (12, 640)})


def _train_net(states, pairs, size, use_attn, pe, epochs, seed, batch_states=8):
    """exp_d5_26.train_eval_cell 로직 복제하되 net도 반환(만족률 롤아웃용). return (net, r2, n_params)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    n_layers, hidden = E26.SIZES[size]; in_dim = 4 + (E26.KPE if pe == "lap" else 0)
    ns = len(states); perm = rng.permutation(ns); ntr = int(0.8*ns)
    tr_s, te_s = set(perm[:ntr].tolist()), set(perm[ntr:].tolist())
    tr = [p for p in pairs if p[0] in tr_s]; te = [p for p in pairs if p[0] in te_s]
    if not tr or not te: return None, float("nan"), 0
    An_t = [states[i][0].to(DEV) for i in range(ns)]; X_t = [torch.tensor(states[i][1][pe], device=DEV) for i in range(ns)]
    by = {}
    for sidx, sw, lab in tr: by.setdefault(sidx, []).append((sw, lab))
    tsi = list(by.keys())
    net = E26.GPSScorer(in_dim, hidden, n_layers, use_attn).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-5); t0 = time.time()
    for ep in range(epochs):
        rng.shuffle(tsi)
        for k in range(0, len(tsi), batch_states):
            opt.zero_grad(); loss = 0.0; m = 0
            for si in tsi[k:k+batch_states]:
                h = net.embed(X_t[si], An_t[si])
                labs = torch.tensor([x[1] for x in by[si]], device=DEV)
                loss = loss + F.mse_loss(net.score_swaps(h, [x[0] for x in by[si]]), labs, reduction="sum"); m += len(labs)
            (loss/max(m, 1)).backward(); opt.step()
        if ep % max(epochs//3, 1) == 0: log.info(f"      [{size}|{net.n_params()//1000}k] ep{ep} ({time.time()-t0:.0f}s)")
    net.eval(); preds, ys = [], []; teb = {}
    for sidx, sw, lab in te: teb.setdefault(sidx, []).append((sw, lab))
    with torch.no_grad():
        for si, lst in teb.items():
            p = net.score_swaps(net.embed(X_t[si], An_t[si]), [x[0] for x in lst]).cpu().numpy()
            preds.extend(p.tolist()); ys.extend([x[1] for x in lst])
    y = np.asarray(ys, np.float32); pr = np.asarray(preds, np.float32)
    r2 = 1 - float(((y-pr)**2).sum())/(float(((y-y.mean())**2).sum())+1e-12)
    return net, r2, net.n_params()


def _policy_sat(net, especs, band, pe, T, k_cand, seed):
    """스코어러를 정책으로: 매 스텝 예측-최대개선 후보 선택(선택엔 참-평가 없음). band 도달률(%)."""
    cfg_none = d0.D0Config(encoder="gcn", pe="none"); abl = cfg_none.cand_cfg(); sat = 0
    for ti, spec in enumerate(especs):
        env = base.SwapEnv(spec, forward_sweep=True)
        G, res = env.reset(7000+seed+ti); G = G.copy(); n = G.number_of_nodes()
        reached = B.worst_scaled(res, band) <= 1.0; rr = _r.Random(999+ti)
        for _ in range(T):
            if reached: break
            cands, _c = base.candidates_for(G, n, abl)
            if not cands: break
            pool = cands if len(cands) <= k_cand else rr.sample(cands, k_cand)
            X = torch.tensor(E26._state_feats(G, n, cfg_none, pe), device=DEV); An = base.norm_adj(G, n).to(DEV)
            with torch.no_grad():
                sc = net.score_swaps(net.embed(X, An), pool)
            base.apply_swap(G, pool[int(sc.argmax())]); res = env.residuals(G)
            if B.worst_scaled(res, band) <= 1.0: reached = True
        sat += int(reached)
    return round(100*sat/max(len(especs), 1), 1)


def run(sizes, n_states, k_cand, band_name, pe, use_attn, epochs, n_eval, T, tag, seed=0):
    t0 = time.time(); band = E26.get_band(band_name)
    ttargets = e37.sample_targets(24, seed=1000+seed)
    log.info(f"데이터 수집(states={n_states}, k={k_cand}) ...")
    states, pairs = E26.collect_pairs(ttargets, band, n_states, k_cand, seed)
    log.info(f"  states={len(states)} pairs={len(pairs)} ({time.time()-t0:.0f}s)")
    etargets = e37.sample_targets(n_eval, seed=7000+seed); especs = [base.make_spec(t) for t in etargets]
    # 베이스라인 만족률(random/greedy) — 동일 eval 타깃·band
    cfg = d0.D0Config(encoder="gcn", pe="none"); cfg.T = T
    rnd = round(100*sum(TB.sat_traj(TB.run_traj("random", sp, cfg, 7000+seed+ti), band) for ti, sp in enumerate(especs))/n_eval, 1)
    grd = round(100*sum(TB.sat_traj(TB.run_traj("greedy", sp, cfg, 7000+seed+ti, greedy_k=k_cand), band) for ti, sp in enumerate(especs))/n_eval, 1)
    log.info(f"베이스라인 @{band_name}: random={rnd} greedy(k{k_cand})={grd}")
    rows = []
    for size in sizes:
        net, r2, npar = _train_net(states, pairs, size, use_attn, pe, epochs, seed)
        if net is None: continue
        psat = _policy_sat(net, especs, band, pe, T, k_cand, seed)
        rows.append(dict(size=size, n_params=npar, r2=round(r2, 3), policy_sat=psat, random_sat=rnd, greedy_sat=grd))
        log.info(f"[{size} {npar//1000}k] R²={r2:.3f}  policy_sat={psat}  (rand {rnd}·greedy {grd}) ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows); df.to_csv(R/f"exp_d5_43_{tag}.csv", index=False)
    _write_md(df, band_name, pe, epochs, n_eval, k_cand, tag, time.time()-t0)
    return df


def _write_md(df, band_name, pe, epochs, n_eval, k_cand, tag, secs):
    rnd = df["random_sat"].iloc[0] if len(df) else 0; grd = df["greedy_sat"].iloc[0] if len(df) else 0
    L = [f"# 13_스케일_만족률_0718.md — GraphGPS 스케일 × (R² + 만족률) (2-1·2-3)\n",
         f"> exp_d5_43_scale_sat.py({secs:.0f}s). 지도 스코어러를 **정책으로 롤아웃**해 만족률 측정 + 더 큰 사이즈.",
         f"> band={band_name}, pe={pe}, epochs={epochs}, eval={n_eval}타깃, k_cand={k_cand}. 정책=예측-최대개선 후보 선택(선택에 참-평가 無).\n",
         f"## 베이스라인 @{band_name}: random={rnd}% · **greedy(k{k_cand})={grd}%**\n",
         "## 사이즈별 R² + 정책 만족률",
         "| size | params | R² | **정책 만족률%** | (random) | (greedy) |",
         "|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        L.append(f"| {r['size']} | {r['n_params']/1e6:.1f}M | {r['r2']:.3f} | **{r['policy_sat']:.1f}** | {r['random_sat']:.1f} | {r['greedy_sat']:.1f} |")
    best = df.loc[df["policy_sat"].idxmax()] if len(df) else None
    L.append(f"\n★**결론**: (2-1) 지도 스코어러 정책의 만족률이 **random 수준이면 무용**(R²가 낮아 후보 변별 실패), "
             "**greedy에 근접하면 amortize 성공**. (2-3) 사이즈↑에도 R²·만족률이 안 오르면 '스케일 무익' 확정 — "
             "파라미터를 더 늘려도(∼15M) 곡선이 안 좋아짐을 실측으로 봉쇄. "
             + (f"실측 최선 만족률={best['policy_sat']:.1f}%({best['size']}, greedy {grd}%). " if best is not None else "")
             + f"raw=`results/exp_d5_43_{tag}.csv`.\n")
    (Path(__file__).parent/"13_스케일_만족률_0718.md").write_text("\n".join(L), encoding="utf-8")
    log.info("wrote 13_스케일_만족률_0718.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=str, default="small,med,large,xlarge,xxlarge")
    ap.add_argument("--n-states", type=int, default=1200); ap.add_argument("--k-cand", type=int, default=12)
    ap.add_argument("--band", type=str, default="u0.4"); ap.add_argument("--pe", type=str, default="lap")
    ap.add_argument("--no-attn", action="store_true"); ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--n-eval", type=int, default=12); ap.add_argument("--T", type=int, default=60)
    ap.add_argument("--tag", type=str, default="scalesat"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    sizes = [s.strip() for s in a.sizes.split(",") if s.strip()]
    if a.smoke:
        log.info("SMOKE: sizes=small,large, n_states=120, epochs=60, n_eval=3, T=15")
        run(["small", "large"], 120, 8, "u0.6", "lap", True, 60, 3, 15, "smoke"); return
    log.info(f"scale+sat: sizes={sizes} n_states={a.n_states} epochs={a.epochs} band={a.band}")
    run(sizes, a.n_states, a.k_cand, a.band, a.pe, not a.no_attn, a.epochs, a.n_eval, a.T, a.tag)


if __name__ == "__main__":
    main()
