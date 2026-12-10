"""
exp_d5_58_scaling_ctrl.py — ★E6 (리뷰 M08 봉쇄): controlled scaling — budget confound 해소 재검증.

배경: exp_d5_32(scaling_rank)에서 large(~2.2M)·xlarge(~6.5M) GraphGPS가 R²≈0·spearman=nan(상수 출력)으로
붕괴했으나, 모든 크기가 *같은 훈련 예산*(150 epoch, lr=2e-3 고정)이었다 → "capacity 한계"가 아니라
"budget/최적화 confound"일 수 있다는 지적(M08). 본 실험은 **budget을 파라미터 수에 비례**시키고
크기별 lr을 스윕하여, "budget을 키우면 큰 모델이 살아나는가"를 사실로 확정한다.

★사전등록 규칙(코드·md에 고정; 결과를 보고 바꾸지 않음):
  [P1] 모델 크기 4단계 = exp_d5_32 그리드의 small(~80k)/med(~0.4M)/large(~2.2M)/xlarge(~6.5M).
  [P2] 기준 budget = small(80k) 모델의 기존 예산 150 epoch(exp_d5_32 full run과 동일).
       budget-scaled 모드: epochs(size) = round(150 × n_params(size)/n_params(small))  (Chinchilla식
       '파라미터당 학습량 상수'; data 고정이므로 epoch에 비례 반영).
       fixed 모드: 전 크기 150 epoch(exp_d5_32 프로토콜 재현 팔).
  [P3] lr sweep {1e-3, 3e-4, 1e-4} × 두 모드 모두. 선택 규칙 = held-out **검증(val) R² 최대**인 lr의
       test 지표를 보고(선택은 val로만; test는 보고 전용).
  [P4] 데이터 = 기존 최대 데이터셋 고정: exp_d5_32 full run과 동일 수집(targets=40, n_states=1200,
       k_cand=16, band u0.4, seed0) + 동일 서브샘플 규칙으로 19000 pairs.
  [P5] split: 동일 state-permutation(default_rng(seed))에서 train 70% / val 10% / test 20%
       — test 20%는 exp_d5_32의 test와 동일 집합(perm[0.8n:]).
  [P6] 두 모드 동일 프로토콜(val 최선 체크포인트 복원 + early stop: eval_every=max(5, budget//200),
       개선 임계 1e-4, patience = 0.2×budget) — 유일한 조작 변수는 epoch 상한.
  [P7] 상수출력 판정: test 예측 std < 1e-5 OR (state별 score std<1e-9인 state 비율 > 0.9).
  [P8] loss=MSE, attn=0, pe=none, weight_decay=1e-5 (exp_d5_32 full run과 동일; lr·budget만 조작).

재사용: exp_d5_26(GPSScorer·collect_pairs·SIZES·KPE·get_band·DEV), exp_d5_32(_ranking_metrics·xlarge·_sample).
멱등: 셀 CSV(results/exp_d5_58_cells/) 존재 시 스킵. --cell size,mode,lr 단일 셀(오케스트레이터 분해용).
Usage:
    python exp_d5_58_scaling_ctrl.py --smoke                      # CPU 가능, 전 경로 검증
    python exp_d5_58_scaling_ctrl.py --cell xlarge,scaled,1e-3    # 단일 셀
    python exp_d5_58_scaling_ctrl.py                              # 남은 셀 전부 + aggregate
    python exp_d5_58_scaling_ctrl.py --aggregate                  # 집계·md만
"""
import argparse, logging, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")   # R8 thread cap
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import exp_d5_26_scaling as base26
import exp_d5_32_scaling_rank as base32                          # _ranking_metrics + SIZES(w/ xlarge) + _sample
import d5_io

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("d5-58")
R = Path(__file__).parent / "results"; R.mkdir(exist_ok=True)
CELLS = R / "exp_d5_58_cells"; CELLS.mkdir(exist_ok=True)
DEV = base26.DEV
SIZES = base32.SIZES                                             # includes xlarge=(8,384)

# ── pre-registered constants (P1–P8) ──
SIZES4 = ["small", "med", "large", "xlarge"]                     # P1
BASE_SIZE, BASE_EPOCHS = "small", 150                            # P2
LRS = [1e-3, 3e-4, 1e-4]                                         # P3
MODES = ["fixed", "scaled"]
DATA_FIXED = 19000                                               # P4
COLLECT = dict(targets=40, n_states=1200, k_cand=16, band="u0.4")  # P4 (= exp_d5_32 full run)
IMPROVE_TH = 1e-4                                                # P6
PRED_STD_TH, STATE_STD_TH, CONST_FRAC_TH = 1e-5, 1e-9, 0.9       # P7


def log_gpu():
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "(unset)")
    avail = torch.cuda.is_available()
    name = torch.cuda.get_device_name(0) if avail else "-"
    log.info(f"CUDA_VISIBLE_DEVICES={cvd}  torch.cuda.is_available()={avail}  gpu={name}  DEV={DEV}")
    if not avail:
        log.info("GPU 없음 → CPU 폴백으로 진행")


def n_params_of(size, pe):
    in_dim = 4 + (base26.KPE if pe == "lap" else 0)
    n_layers, hidden = SIZES[size]
    return base26.GPSScorer(in_dim, hidden, n_layers, False).n_params()


def budget_epochs(size, base_size, base_epochs, pe):
    return max(base_epochs, int(round(base_epochs * n_params_of(size, pe) / n_params_of(base_size, pe))))


# ─────────────────────────── data (collect once, cache to disk) ───────────────────────────
def get_data(seed, band_name, targets, n_states, k_cand):
    """Collect (or load cached) states+pairs — identical protocol to exp_d5_32 full run (P4)."""
    p = R / f"exp_d5_58_data_b{band_name}_t{targets}_n{n_states}_k{k_cand}_seed{seed}.pt"
    if p.exists():
        d = torch.load(p, map_location="cpu", weights_only=False)
        log.info(f"[data] cache hit {p.name}: {len(d['states'])} states, {len(d['pairs'])} pairs")
        return d["states"], d["pairs"]
    band = base26.get_band(band_name)
    ttargets = base32._sample(targets, seed)
    log.info(f"[data] collecting {n_states} states (targets={targets}, k_cand={k_cand}, band={band_name})…")
    t0 = time.time()
    states, pairs = base26.collect_pairs(ttargets, band, n_states, k_cand, seed)
    states = [(An.cpu(), feats, w0) for An, feats, w0 in states]
    torch.save({"states": states, "pairs": pairs,
                "params": dict(seed=seed, band=band_name, targets=targets, n_states=n_states, k_cand=k_cand)}, p)
    log.info(f"[data] {len(states)} states, {len(pairs)} pairs ({time.time()-t0:.0f}s) → cached {p.name}")
    return states, pairs


def subsample_pairs(pairs, n, seed):
    """P4: identical subsample rule to exp_d5_32 (default_rng(seed).choice)."""
    if n >= len(pairs):
        return pairs
    return [pairs[i] for i in np.random.default_rng(seed).choice(len(pairs), n, replace=False)]


# ─────────────────────────── train / eval one cell ───────────────────────────
def _group(pairs_subset):
    by = {}
    for sidx, sw, lab in pairs_subset:
        by.setdefault(sidx, []).append((sw, lab))
    return by


def _eval_split(net, X_t, An_t, by):
    preds, ys, ss_scores, ss_impr = [], [], [], []
    net.eval()
    with torch.no_grad():
        for si, lst in by.items():
            h = net.embed(X_t[si], An_t[si])
            sc = net.score_swaps(h, [x[0] for x in lst]).cpu().numpy()
            im = np.array([x[1] for x in lst], np.float32)
            preds.extend(sc.tolist()); ys.extend(im.tolist()); ss_scores.append(sc); ss_impr.append(im)
    y = np.asarray(ys, np.float32); pr = np.asarray(preds, np.float32)
    r2 = 1.0 - float(((y - pr) ** 2).sum()) / (float(((y - y.mean()) ** 2).sum()) + 1e-12)
    return r2, pr, ss_scores, ss_impr


def train_eval_ctrl(states, pairs, size, pe, lr, epochs, seed, eval_every=None, batch_states=8, k=3):
    """P5/P6: 70/10/20 state split, val-best checkpoint + early stop; returns full metric dict."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    n_layers, hidden = SIZES[size]; in_dim = 4 + (base26.KPE if pe == "lap" else 0)
    n_states = len(states); perm = rng.permutation(n_states)     # same perm as exp_d5_32 (same seed)
    ntr, nva = int(0.7 * n_states), int(0.8 * n_states)
    tr_set, va_set, te_set = set(perm[:ntr].tolist()), set(perm[ntr:nva].tolist()), set(perm[nva:].tolist())
    tr = [p for p in pairs if p[0] in tr_set]
    va_by = _group([p for p in pairs if p[0] in va_set])
    te_by = _group([p for p in pairs if p[0] in te_set])
    if not tr or not va_by or not te_by:
        return None
    An_t = [states[i][0].to(DEV) for i in range(n_states)]
    X_t = [torch.tensor(states[i][1][pe], device=DEV) for i in range(n_states)]
    by_state = _group(tr); tr_sidx = list(by_state.keys())
    net = base26.GPSScorer(in_dim, hidden, n_layers, False).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)          # P8 (wd 동일, lr만 조작)
    ee = eval_every or max(5, epochs // 200)                                    # P6
    patience_evals = max(3, int(round(0.2 * epochs / ee)))                      # P6: patience = 0.2×budget
    best_val, best_sd, best_ep, since = -np.inf, None, -1, 0
    t0 = time.time(); ep_run = 0
    for ep in range(epochs):
        net.train(); rng.shuffle(tr_sidx)
        for kk in range(0, len(tr_sidx), batch_states):
            batch = tr_sidx[kk:kk + batch_states]
            opt.zero_grad(); loss = 0.0; m = 0
            for si in batch:
                h = net.embed(X_t[si], An_t[si])
                labs = torch.tensor([x[1] for x in by_state[si]], device=DEV)
                pred = net.score_swaps(h, [x[0] for x in by_state[si]])
                loss = loss + F.mse_loss(pred, labs, reduction="sum"); m += len(labs)
            (loss / max(m, 1)).backward(); opt.step()
        ep_run = ep + 1
        if (ep + 1) % ee == 0 or ep == epochs - 1:
            val_r2, _, _, _ = _eval_split(net, X_t, An_t, va_by)
            if val_r2 > best_val + IMPROVE_TH:
                best_val, best_ep, since = val_r2, ep + 1, 0
                best_sd = {kk2: v.detach().cpu().clone() for kk2, v in net.state_dict().items()}
            else:
                since += 1
            if (ep + 1) % max(ee * 5, 1) == 0 or ep == epochs - 1:
                log.info(f"      [{size}|lr{lr:g}] ep{ep+1}/{epochs} val_r2={val_r2:+.4f} "
                         f"best={best_val:+.4f}@{best_ep} ({time.time()-t0:.0f}s)")
            if since > patience_evals:
                log.info(f"      [{size}|lr{lr:g}] early stop @ep{ep+1} (no val gain for {since} evals)")
                break
    if best_sd is not None:
        net.load_state_dict(best_sd)                                            # P6: val-best restore
    r2, pr, ss_scores, ss_impr = _eval_split(net, X_t, An_t, te_by)
    pred_std = float(np.std(pr))
    const_frac = float(np.mean([np.std(s) < STATE_STD_TH for s in ss_scores])) if ss_scores else float("nan")
    out = dict(r2=r2, val_r2=float(best_val), best_epoch=best_ep, epochs_run=ep_run,
               n_params=net.n_params(), n_train=len(tr), n_val=sum(len(v) for v in va_by.values()),
               n_test=sum(len(v) for v in te_by.values()), pred_std=pred_std, const_frac=const_frac,
               const_output=int(pred_std < PRED_STD_TH or const_frac > CONST_FRAC_TH),  # P7
               train_s=round(time.time() - t0, 1))
    out.update(base32._ranking_metrics(ss_scores, ss_impr, k=k))
    return out


# ─────────────────────────── cells (idempotent) ───────────────────────────
def cell_path(tag, size, mode, lr, seed):
    return CELLS / f"exp_d5_58_{tag}_{size}_{mode}_lr{lr:.0e}_seed{seed}.csv"


def run_cell(a, states, pairs, size, mode, lr):
    p = cell_path(a.tag, size, mode, lr, a.seed)
    if p.exists() and not a.force:
        log.info(f"[skip] {p.name} exists")
        return
    epochs = budget_epochs(size, a.base_size, a.base_epochs, a.pe) if mode == "scaled" else a.base_epochs
    if a.epoch_cap and epochs > a.epoch_cap:
        log.info(f"[cell] epoch cap {epochs}→{a.epoch_cap}")
        epochs = a.epoch_cap
    sub = subsample_pairs(pairs, a.data_fixed, a.seed)
    log.info(f"[cell] {size} mode={mode} lr={lr:g} epochs={epochs} pairs={len(sub)}")
    r = train_eval_ctrl(states, sub, size, a.pe, lr, epochs, a.seed, eval_every=a.eval_every or None)
    if r is None:
        log.warning(f"[cell] {size}/{mode}/lr{lr:g}: empty split — skipped"); return
    row = dict(exp="exp_d5_58", tag=a.tag, seed=a.seed, band=a.band, pe=a.pe, size=size,
               n_layers=SIZES[size][0], hidden=SIZES[size][1], n_params=r["n_params"], mode=mode, lr=lr,
               base_epochs=a.base_epochs, epochs_budget=epochs, epochs_run=r["epochs_run"],
               best_epoch=r["best_epoch"], data=len(sub), val_r2=round(r["val_r2"], 4), r2=round(r["r2"], 4),
               spearman=round(r["spearman"], 4), kendall=round(r["kendall"], 4),
               top1_regret=round(r["top1_regret"], 4), topk_recall=round(r["topk_recall"], 4),
               pairwise_acc=round(r["pairwise_acc"], 4), pred_std=r["pred_std"],
               const_frac=round(r["const_frac"], 3), const_output=r["const_output"],
               train_s=r["train_s"], git=d5_io.git_commit())
    pd.DataFrame([row]).to_csv(p, index=False)
    log.info(f"[cell] {size:6s} {mode:6s} lr={lr:g} → R²={r['r2']:+.3f} val={r['val_r2']:+.3f} "
             f"spearman={r['spearman']:+.3f} pairAcc={r['pairwise_acc']:.3f} const={r['const_output']} "
             f"(best_ep={r['best_epoch']}/{epochs}, {r['train_s']:.0f}s) → {p.name}")


# ─────────────────────────── aggregate + md ───────────────────────────
MD_MAIN = Path(__file__).parent / "260807_E6_scaling_ctrl.md"
MARK_B, MARK_E = "<!-- AUTO-RESULTS:BEGIN -->", "<!-- AUTO-RESULTS:END -->"


def _d32_ref(pe, data):
    p = R / "exp_d5_32_rank_seed0.csv"
    if not p.exists():
        return {}
    d = pd.read_csv(p)
    d = d[(d.pe == pe) & (d.data == data) & (d.loss == "mse")]
    return {r["size"]: r for _, r in d.iterrows()}


def aggregate(a):
    files = sorted(CELLS.glob(f"exp_d5_58_{a.tag}_*_seed*.csv"))
    if not files:
        log.warning(f"[agg] no cell csvs for tag={a.tag}"); return
    raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raw.to_csv(R / f"exp_d5_58_{a.tag}_raw.csv", index=False)
    # P3: per (size, mode, seed) select lr with best VAL R²; report test metrics
    sel = raw.loc[raw.groupby(["size", "mode", "seed"])["val_r2"].idxmax()].copy()
    ref = _d32_ref(a.pe, a.data_fixed)
    sel["d32_r2"] = [float(ref[s]["r2"]) if s in ref else np.nan for s in sel["size"]]
    sel["d32_spearman"] = [float(ref[s]["spearman"]) if s in ref else np.nan for s in sel["size"]]
    order = {s: i for i, s in enumerate(SIZES)}
    sel = sel.sort_values(["seed", "mode", "size"], key=lambda c: c.map(order) if c.name == "size" else c)
    sel.to_csv(R / f"exp_d5_58_{a.tag}_summary.csv", index=False)
    log.info(f"[agg] raw={len(raw)} rows, summary={len(sel)} rows → exp_d5_58_{a.tag}_{{raw,summary}}.csv")
    # markdown block
    lines = [f"집계 시각: {time.strftime('%Y-%m-%d %H:%M')} · git {d5_io.git_commit()} · "
             f"셀 {len(raw)}/{len(SIZES4)*len(MODES)*len(LRS)} 완료 (lr 선택 규칙: val R² 최대, P3)", ""]
    lines += ["| size | params | mode | best lr | epochs(budget) | best_ep | test R² | spearman | pairAcc "
              "| top1_regret | 상수출력 | d5_32 R²(참조) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in sel.iterrows():
        lines.append(f"| {r['size']} | {r['n_params']:,} | {r['mode']} | {r['lr']:g} | {r['epochs_budget']} "
                     f"| {r['best_epoch']} | {r['r2']:+.3f} | {r['spearman']:+.3f} | {r['pairwise_acc']:.3f} "
                     f"| {r['top1_regret']:.3f} | {'예' if r['const_output'] else '아니오'} "
                     f"| {'' if np.isnan(r['d32_r2']) else format(r['d32_r2'], '+.3f')} |")
    lines.append("")
    for size in [s for s in SIZES4 if s in set(sel["size"])]:
        fx = sel[(sel["size"] == size) & (sel["mode"] == "fixed")]
        sc = sel[(sel["size"] == size) & (sel["mode"] == "scaled")]
        if len(fx) and len(sc):
            fx, sc = fx.iloc[0], sc.iloc[0]
            lines.append(f"- **{size}**: fixed-budget 최선 R²={fx['r2']:+.3f}(상수출력 {'예' if fx['const_output'] else '아니오'}) "
                         f"→ budget-scaled({sc['epochs_budget']}ep) 최선 R²={sc['r2']:+.3f}"
                         f"(상수출력 {'예' if sc['const_output'] else '아니오'}), Δ={sc['r2']-fx['r2']:+.3f}")
    block = "\n".join(lines)
    md = MD_MAIN if a.tag == "ctrl" else R / f"exp_d5_58_{a.tag}_result.md"
    if md.exists() and MARK_B in md.read_text():
        t = md.read_text()
        pre, rest = t.split(MARK_B, 1); _, post = rest.split(MARK_E, 1)
        md.write_text(pre + MARK_B + "\n" + block + "\n" + MARK_E + post)
    else:
        hdr = f"# exp_d5_58 ({a.tag}) 결과\n\n" if md != MD_MAIN else ""
        with open(md, "a") as f:
            f.write(f"{hdr}\n{MARK_B}\n{block}\n{MARK_E}\n")
    log.info(f"[agg] md updated → {md}")


# ─────────────────────────── main ───────────────────────────
def all_cells(a):
    return [(s, m, lr) for s in a.sizes for m in a.modes for lr in a.lrs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--band", type=str, default=COLLECT["band"])
    ap.add_argument("--targets", type=int, default=COLLECT["targets"])
    ap.add_argument("--n-states", type=int, default=COLLECT["n_states"])
    ap.add_argument("--k-cand", type=int, default=COLLECT["k_cand"])
    ap.add_argument("--data-fixed", type=int, default=DATA_FIXED)
    ap.add_argument("--pe", type=str, default="none")            # P8
    ap.add_argument("--sizes", type=str, default=",".join(SIZES4))
    ap.add_argument("--modes", type=str, default=",".join(MODES))
    ap.add_argument("--lrs", type=str, default=",".join(f"{x:g}" for x in LRS))
    ap.add_argument("--base-size", type=str, default=BASE_SIZE)
    ap.add_argument("--base-epochs", type=int, default=BASE_EPOCHS)
    ap.add_argument("--epoch-cap", type=int, default=0, help="0=사전등록 규칙 그대로(무제한)")
    ap.add_argument("--eval-every", type=int, default=0, help="0=auto max(5, budget//200)")
    ap.add_argument("--cell", type=str, default="", help="단일 셀: size,mode,lr (예: xlarge,scaled,1e-3)")
    ap.add_argument("--aggregate", action="store_true"); ap.add_argument("--force", action="store_true")
    ap.add_argument("--tag", type=str, default="ctrl"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    log_gpu()
    if a.smoke:                                                  # 최소 크기·짧은 훈련으로 전 경로 검증
        a.tag, a.targets, a.n_states, a.k_cand = "smoke", 3, 24, 6
        a.data_fixed, a.base_size, a.base_epochs = 120, "tiny", 4
        a.sizes, a.modes, a.lrs = ["tiny", "small"], ["fixed", "scaled"], [1e-3]
        a.epoch_cap, a.eval_every = 12, 2
    else:
        a.sizes = a.sizes.split(","); a.modes = a.modes.split(","); a.lrs = [float(x) for x in a.lrs.split(",")]
    if a.aggregate:
        aggregate(a); return
    d5_io.save_manifest("exp_d5_58", a.tag, dict(seed=a.seed, band=a.band, targets=a.targets,
                        n_states=a.n_states, k_cand=a.k_cand, data_fixed=a.data_fixed, pe=a.pe,
                        sizes=a.sizes, modes=a.modes, lrs=a.lrs, base_size=a.base_size,
                        base_epochs=a.base_epochs, epoch_cap=a.epoch_cap))
    states, pairs = get_data(a.seed, a.band, a.targets, a.n_states, a.k_cand)
    if a.cell:
        s, m, lr = a.cell.split(",")
        run_cell(a, states, pairs, s, m, float(lr)); return
    todo = all_cells(a)
    log.info(f"cells: {len(todo)} (sizes={a.sizes} × modes={a.modes} × lrs={a.lrs})")
    for s, m, lr in todo:
        run_cell(a, states, pairs, s, m, lr)
    aggregate(a)


if __name__ == "__main__":
    main()
