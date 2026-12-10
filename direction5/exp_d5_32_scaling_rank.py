"""
exp_d5_32_scaling_rank.py — ★R1 (Critics 반론1 봉쇄) + T2-1 스케일업: GraphGPS 스케일링에 RANKING 지표 추가.

비판 핵심: "R²만 측정하면 부족 — 정책은 참값 회귀가 아니라 후보 순위매김이 필요. R² 낮아도 ranking 좋으면
정책은 유용할 수 있다." ⟹ exp_d5_26(R²만)에 **ranking 지표**를 추가:
  - Spearman·Kendall 순위상관, pairwise ranking accuracy, top-k recall, ★top-1 regret(예측 top-1의 참 개선 손실).
목적함수도 MSE vs pairwise ranking loss 비교(--loss). 모델크기×데이터×pe 스케일링으로 R²와 ranking을 함께.
★판정: R²·ranking 둘 다 평평 → "정보 부족" 강화 / R²낮은데 ranking↑ → "회귀 목적 부적합" / ranking↑ → 후보선별 유용.

★스케일업(T2-1): 제출용 목표 params 1M→50M·data 10⁵→10⁷은 **클러스터/카메라 작업**(data 10⁷ = 10⁷ residual eval ≈
수일). 본 스크립트는 **현실 규모**(params~수M, data~수만)로 곡선 형태를 확정 — 파일럿(exp_d5_26)보다 큰 size/data.

재사용: exp_d5_26(GPSScorer·collect_pairs·SIZES·KPE·get_band·DEV). Usage:
    python exp_d5_32_scaling_rank.py --smoke
    python exp_d5_32_scaling_rank.py --targets 40 --n-states 1500 --k-cand 16 --sizes tiny,small,med,large \
        --data 1000,3000,10000,25000 --pe none,lap --loss mse --epochs 300 --tag rank
"""
import argparse, logging, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from scipy import stats as st
import exp_d5_26_scaling as base26                               # reuse model + data collection
import d5_io
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("d5-32"); R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True); DEV = base26.DEV
SIZES = dict(base26.SIZES); SIZES["xlarge"] = (8, 384)          # scale-up: add xlarge (~several M params)


def _ranking_metrics(state_scores, state_impr, k=3):
    """per-state ranking metrics averaged over states. Each arg = list of (scores, true_impr) np arrays."""
    sp, kt, p1reg, recall, pacc, n = [], [], [], [], [], 0
    for scores, impr in zip(state_scores, state_impr):
        if len(impr) < 3 or np.std(impr) < 1e-9:
            continue
        n += 1
        if np.std(scores) > 1e-12:
            sp.append(st.spearmanr(scores, impr).correlation)
            kt.append(st.kendalltau(scores, impr).correlation)
        pb = int(np.argmax(scores)); tb = int(np.argmax(impr))
        p1reg.append(float(impr[tb] - impr[pb]))                 # top-1 regret (>=0, lower=better)
        topk = set(np.argsort(-impr)[:k].tolist()); recall.append(int(pb in topk))
        # pairwise accuracy: fraction of pairs where score order matches impr order
        m = len(impr); agree = tot = 0
        for i in range(m):
            for j in range(i+1, m):
                di, ds = impr[i]-impr[j], scores[i]-scores[j]
                if abs(di) < 1e-12: continue
                agree += int((ds > 0) == (di > 0)); tot += 1
        if tot: pacc.append(agree/tot)
    nan = float("nan")
    return dict(n_states_eval=n,
                spearman=float(np.nanmean(sp)) if sp else nan, kendall=float(np.nanmean(kt)) if kt else nan,
                top1_regret=float(np.mean(p1reg)) if p1reg else nan,
                topk_recall=float(np.mean(recall)) if recall else nan,
                pairwise_acc=float(np.mean(pacc)) if pacc else nan)


def train_eval_rank(states, pairs, size, use_attn, pe, epochs, seed, loss_type="mse", batch_states=8, k=3):
    """Train GPS scorer; return R² + ranking metrics on held-out states."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    n_layers, hidden = SIZES[size]; in_dim = 4 + (base26.KPE if pe == "lap" else 0)
    n_states = len(states); perm = rng.permutation(n_states); ntr = int(0.8*n_states)
    tr_set, te_set = set(perm[:ntr].tolist()), set(perm[ntr:].tolist())
    tr = [p for p in pairs if p[0] in tr_set]; te = [p for p in pairs if p[0] in te_set]
    if not tr or not te: return None
    An_t = [states[i][0].to(DEV) for i in range(n_states)]
    X_t = [torch.tensor(states[i][1][pe], device=DEV) for i in range(n_states)]
    by_state = {}
    for sidx, sw, lab in tr: by_state.setdefault(sidx, []).append((sw, lab))
    tr_sidx = list(by_state.keys())
    net = base26.GPSScorer(in_dim, hidden, n_layers, use_attn).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-5); t0 = time.time()
    for ep in range(epochs):
        rng.shuffle(tr_sidx)
        for kk in range(0, len(tr_sidx), batch_states):
            batch = tr_sidx[kk:kk+batch_states]; opt.zero_grad(); loss = 0.0; m = 0
            for si in batch:
                h = net.embed(X_t[si], An_t[si]); sws = [x[0] for x in by_state[si]]
                labs = torch.tensor([x[1] for x in by_state[si]], device=DEV); pred = net.score_swaps(h, sws)
                if loss_type == "pairwise" and len(labs) >= 2:
                    # pairwise margin ranking loss over all pairs within the state
                    dl = labs.unsqueeze(0) - labs.unsqueeze(1); dp = pred.unsqueeze(0) - pred.unsqueeze(1)
                    mask = (dl.abs() > 1e-9)
                    loss = loss + F.relu(0.05 - torch.sign(dl)*dp)[mask].sum(); m += int(mask.sum())
                else:
                    loss = loss + F.mse_loss(pred, labs, reduction="sum"); m += len(labs)
            (loss/max(m, 1)).backward(); opt.step()
        if ep % max(epochs//3, 1) == 0:
            log.info(f"      [{size}|attn{int(use_attn)}|{pe}|{loss_type}] ep{ep} ({time.time()-t0:.0f}s)")
    # eval on held-out states
    net.eval(); preds, ys, ss_scores, ss_impr = [], [], [], []
    te_by = {}
    for sidx, sw, lab in te: te_by.setdefault(sidx, []).append((sw, lab))
    with torch.no_grad():
        for si, lst in te_by.items():
            h = net.embed(X_t[si], An_t[si]); sc = net.score_swaps(h, [x[0] for x in lst]).cpu().numpy()
            im = np.array([x[1] for x in lst], np.float32)
            preds.extend(sc.tolist()); ys.extend(im.tolist()); ss_scores.append(sc); ss_impr.append(im)
    y = np.asarray(ys, np.float32); pr = np.asarray(preds, np.float32)
    ss_res = float(((y-pr)**2).sum()); ss_tot = float(((y-y.mean())**2).sum())+1e-12
    out = dict(r2=1-ss_res/ss_tot, n_params=net.n_params(), n_train=len(tr), n_test=len(te))
    out.update(_ranking_metrics(ss_scores, ss_impr, k=k)); return out


def run(seed, targets, n_states, k_cand, band_name, sizes, datas, pe_opts, loss_type, epochs, use_attn, tag):
    band = base26.get_band(band_name); ttargets = _sample(targets, seed)
    d5_io.save_manifest("exp_d5_32", tag, dict(seed=seed, band=band_name, targets=targets, n_states=n_states,
                        k_cand=k_cand, sizes=sizes, datas=datas, pe=pe_opts, loss=loss_type, epochs=epochs))
    log.info(f"[seed{seed}] collecting {n_states} states (k_cand={k_cand}, band={band_name})…"); t0 = time.time()
    states, pairs = base26.collect_pairs(ttargets, band, n_states, k_cand, seed)
    log.info(f"[seed{seed}] {len(states)} states, {len(pairs)} pairs ({time.time()-t0:.0f}s)")
    rows = []
    for pe in pe_opts:
        for size in sizes:
            for nd in datas:
                sub = pairs if nd >= len(pairs) else [pairs[i] for i in
                      np.random.default_rng(seed).choice(len(pairs), nd, replace=False)]
                r = train_eval_rank(states, sub, size, bool(use_attn), pe, epochs, seed, loss_type)
                if r is None: continue
                row = dict(exp="exp_d5_32", tag=tag, seed=seed, band=band_name, pe=pe, loss=loss_type, attn=int(use_attn),
                           size=size, n_layers=SIZES[size][0], hidden=SIZES[size][1], n_params=r["n_params"], data=nd,
                           n_pairs_used=min(nd, len(pairs)), r2=round(r["r2"], 4), spearman=round(r["spearman"], 4),
                           kendall=round(r["kendall"], 4), top1_regret=round(r["top1_regret"], 4),
                           topk_recall=round(r["topk_recall"], 4), pairwise_acc=round(r["pairwise_acc"], 4))
                rows.append(row)
                log.info(f"    {size:6s} {pe:4s} {loss_type:8s} data={nd:>6} params={r['n_params']:>8} → "
                         f"R²={r['r2']:+.3f} spearman={r['spearman']:+.3f} top1reg={r['top1_regret']:.3f} "
                         f"recall@3={r['topk_recall']:.3f} pairAcc={r['pairwise_acc']:.3f}")
                pd.DataFrame(rows).to_csv(R/f"exp_d5_32_{tag+'_' if tag else ''}seed{seed}.csv", index=False)
    log.info(f"[seed{seed}] done ({time.time()-t0:.0f}s). rows={len(rows)}")


def _sample(n, seed):
    sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
    import exp37_random300_learned_vs_fixed as e37
    return e37.sample_targets(n, seed=1000+seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--targets", type=int, default=40)
    ap.add_argument("--n-states", type=int, default=1500); ap.add_argument("--k-cand", type=int, default=16)
    ap.add_argument("--band", type=str, default="u0.4"); ap.add_argument("--sizes", type=str, default="tiny,small,med,large")
    ap.add_argument("--data", type=str, default="1000,3000,10000,25000"); ap.add_argument("--pe", type=str, default="none,lap")
    ap.add_argument("--loss", type=str, default="mse"); ap.add_argument("--attn", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=300); ap.add_argument("--tag", type=str, default="rank")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        log.info(f"SMOKE device={DEV}")
        run(0, targets=3, n_states=60, k_cand=8, band_name="u0.4", sizes=["tiny","small"], datas=[150, 400],
            pe_opts=["none","lap"], loss_type="mse", epochs=8, use_attn=0, tag="smoke")
        # also smoke the pairwise loss path
        run(0, targets=3, n_states=40, k_cand=8, band_name="u0.4", sizes=["tiny"], datas=[300],
            pe_opts=["none"], loss_type="pairwise", epochs=8, use_attn=0, tag="smoke_pw")
        return
    sizes = a.sizes.split(","); datas = [int(x) for x in a.data.split(",")]; pe_opts = a.pe.split(",")
    log.info(f"device={DEV} sizes={sizes} data={datas} pe={pe_opts} loss={a.loss} attn={a.attn}")
    run(a.seed, a.targets, a.n_states, a.k_cand, a.band, sizes, datas, pe_opts, a.loss, a.epochs, a.attn, a.tag)


if __name__ == "__main__":
    main()
