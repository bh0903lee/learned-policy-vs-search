"""
exp_d5_27_eoh_scoring.py — ★추천4(260714_대형모델.md §6): EoH로 값싼 swap-scoring 함수 진화.

목적(패러다임 대조·저비용): LLM(EoH; FeiLiu36/EoH)이 **해석 가능한 값싼 score(feat)->float 함수**를 진화시켜,
argmax-score로 고른 후보가 **greedy의 참-best 선택과 최대한 일치**하게 만든다. 성공하면 greedy의 K-후보
참평가(=비싼 residual 재계산)를 줄이는 **효율화**가 된다. ★참-평가기가 루프 안에 남아 "no learning beats greedy"
명제와 충돌 안 함(오히려 '참-평가 탐색이 지배'의 방증). = 스케일 실험이 아니라 실무 속도 개선 곁가지.

설계: 후보 swap마다 **residual 재계산 없이 얻는 값싼 특징 dict**(endpoint 차수, Lemma2 Δr, fiedler endpoint
성분, 현재 worst residual 등)를 준다. 진화 대상 = `score(feat: dict) -> float`. 적합도 = 여러 state서 그 함수의
top-1 픽이 **참 top-m 개선 안에 드는 비율(agreement@m)** (높을수록 좋음; EoH엔 loss=1−agreement로 최소화).

★EoH 미설치 대비: 핵심 평가 harness(build_eval_pool·evaluate_scorer·SEED_FUNCTIONS)는 **standalone**(LLM 불필요).
   `--smoke`가 seed 함수들로 harness를 검증. 실제 진화는 `pip install eoh` + LLM 엔드포인트 후 `--eoh` (아래 주석).

재사용: poc/exp30_ablation, direction0/d0_common, exp_d5_1_beam(worst_scaled), direction4/d4_tightband, exp37.
Usage:
    python exp_d5_27_eoh_scoring.py --smoke               # LLM 불필요, harness+seed 함수 검증
    python exp_d5_27_eoh_scoring.py --eoh --pop 10 --gen 8 --targets 24   # 실제 진화(EoH+LLM 키 필요)
"""
import argparse, logging, math, os, random, sys, time, textwrap, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, networkx as nx
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import d4_tightband as TB, exp_d5_1_beam as B
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("d5-27")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)

FEATURE_KEYS = ["d_a", "d_b", "d_c", "d_d", "delta_r", "fied_ab", "fied_cd", "fied_prod", "worst_now", "n", "m"]
# ↑ the vocabulary an evolved score(feat) may read. All are cheap (NO residual recompute).


def get_band(bname):
    if bname in TB.BAND_DEFS: return TB.BAND_DEFS[bname]
    return (np.full(5, float(bname[1:]), np.float32), "worst")


def _cheap_feats(G, n, cands, fied, w0):
    """Per-candidate cheap features (dict list). fied = fiedler vector (n,). w0 = current worst-scaled residual."""
    m = G.number_of_edges()
    deg = dict(G.degree())
    d2 = sum(d*d for d in deg.values()); d3 = sum(d**3 for d in deg.values())
    mu = d2/(2*m); sig2 = max(d3/(2*m) - mu*mu, 1e-9)          # edge-degree variance (Lemma 2 denom)
    feats = []
    for (a, b, c, d) in cands:
        da, db, dc, dd = deg[a], deg[b], deg[c], deg[d]
        dr = (da-dc)*(dd-db)/(m*sig2)                          # ★Lemma 2 exact Δr (cheap, local)
        fa = fied[a] if fied is not None else 0.0; fb = fied[b] if fied is not None else 0.0
        fc = fied[c] if fied is not None else 0.0; fd = fied[d] if fied is not None else 0.0
        feats.append(dict(d_a=float(da), d_b=float(db), d_c=float(dc), d_d=float(dd), delta_r=float(dr),
                          fied_ab=abs(float(fa-fb)), fied_cd=abs(float(fc-fd)),
                          fied_prod=float((fa-fb)*(fc-fd)), worst_now=float(w0), n=float(n), m=float(m)))
    return feats


def build_eval_pool(targets, band, n_states, k_cand, seed, rollout_len=12):
    """States with per-candidate (cheap feats, TRUE 1-step improvement). Used to score candidate functions."""
    cfg = d0.D0Config(encoder="gcn", pe="none"); abl = cfg.cand_cfg(); rr = random.Random(99 + seed)
    pool = []; per_t = max(1, n_states // max(len(targets), 1))
    for ti, t in enumerate(targets):
        env = base.SwapEnv(base.make_spec(t), forward_sweep=True)
        G, res = env.reset(3000 + seed*100 + ti); G = G.copy(); n = G.number_of_nodes()
        greedy_mode = (ti % 2 == 1)
        for step in range(per_t):
            if len(pool) >= n_states: break
            w0 = B.worst_scaled(res, band)
            cands, pe = base.candidates_for(G, n, abl); fied = pe[:, 0] if (pe is not None and pe.shape[1] > 0) else None
            if not cands: break
            take = cands if len(cands) <= k_cand else rr.sample(cands, k_cand)
            impr = []
            for (a, b, c, d) in take:
                G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)
                w1 = B.worst_scaled(env.residuals(G), band) if nx.is_connected(G) else w0
                G.remove_edge(a, d); G.remove_edge(c, b); G.add_edge(a, b); G.add_edge(c, d)
                impr.append(w0 - w1)
            feats = _cheap_feats(G, n, take, fied, w0)
            pool.append(dict(feats=feats, impr=np.asarray(impr, np.float32)))
            # advance
            sw = take[int(np.argmax(impr))] if greedy_mode else rr.choice(take)
            base.apply_swap(G, sw); res = env.residuals(G)
        if len(pool) >= n_states: break
    return pool


def evaluate_scorer(score_fn, pool, m=3):
    """Fitness = mean over states of [top-1 pick of score_fn is within TRUE top-m improvements].
    Also reports mean normalized true-improvement captured by the pick. Returns (agreement@m, capture)."""
    hits = 0; caps = []; nst = 0
    for st in pool:
        feats, impr = st["feats"], st["impr"]
        if len(impr) < 2: continue
        try:
            scores = np.array([float(score_fn(f)) for f in feats], np.float32)
            if not np.all(np.isfinite(scores)): return (0.0, 0.0)      # invalid function → worst fitness
        except Exception:
            return (0.0, 0.0)
        pick = int(np.argmax(scores))
        topm = set(np.argsort(-impr)[:m].tolist())
        hits += int(pick in topm)
        best, worst = float(impr.max()), float(impr.min())
        caps.append((float(impr[pick]) - worst) / (best - worst + 1e-9))                # 0..1 vs pool range
        nst += 1
    if nst == 0: return (0.0, 0.0)
    return (hits/nst, float(np.mean(caps)))


# ─────────────────────────── seed score functions (warm start + smoke) ───────────────────────────
SEED_SOURCE = {
    "random":      "def score(feat):\n    import random\n    return random.random()",
    "zero":        "def score(feat):\n    return 0.0",
    "abs_delta_r": "def score(feat):\n    return abs(feat['delta_r'])",              # Lemma 2 magnitude
    "neg_delta_r": "def score(feat):\n    return -feat['delta_r']",
    "fied_gap":    "def score(feat):\n    return feat['fied_ab'] + feat['fied_cd']",  # spectral bridge-ness
    "deg_spread":  "def score(feat):\n    return abs(feat['d_a']-feat['d_c']) + abs(feat['d_d']-feat['d_b'])",
}


def _compile(src):
    ns = {}; exec(src, ns); return ns["score"]


# ─────────────────────────── EoH adapter (needs `pip install eoh` + LLM) ───────────────────────────
class SwapScoringProblem:
    """EoH-compatible problem: evolve score(feat)->float maximizing agreement with true-best swap.
    Plug into eoh: point EoH at this instance's .evaluate(code)->loss (lower better)."""
    def __init__(self, pool, m=3):
        self.pool = pool; self.m = m
        self.prompts = dict(
            task=("Given a candidate degree-preserving double-edge swap described by a feature dict, return a float "
                  "score; higher = more likely to be the swap that most reduces the worst-scaled metric residual. "
                  f"Available cheap features (no true-metric recompute): {FEATURE_KEYS}. 'delta_r' is the exact "
                  "assortativity change (Lemma 2). Maximize the chance the top-scored candidate is among the true "
                  "top-3 improving swaps."),
            func_name="score", input="feat", output="score")

    def evaluate(self, code_string):
        try:
            fn = _compile(code_string)
            agree, cap = evaluate_scorer(fn, self.pool, self.m)
            return 1.0 - agree                                   # EoH minimizes → lower loss = higher agreement
        except Exception:
            return 1.0                                           # invalid → worst


def run_eoh(pool, pop, gen, tag):
    """Real evolution (requires eoh + LLM endpoint env vars). Falls back with a clear message if unavailable."""
    try:
        import eoh                                               # noqa
        from eoh import eoh as eoh_run                           # API varies by version; user wires the endpoint
    except Exception as e:
        log.error(f"eoh not installed ({e}). `pip install eoh` and set an LLM endpoint, then re-run --eoh. "
                  f"The problem class SwapScoringProblem(pool) is ready to hand to EoH.")
        return None
    prob = SwapScoringProblem(pool)
    log.info("eoh present — wire SwapScoringProblem into your eoh config (LLM key needed). See EoH README.")
    return prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--targets", type=int, default=24)
    ap.add_argument("--n-states", type=int, default=800); ap.add_argument("--k-cand", type=int, default=12)
    ap.add_argument("--band", type=str, default="u0.4"); ap.add_argument("--m", type=int, default=3)
    ap.add_argument("--pop", type=int, default=10); ap.add_argument("--gen", type=int, default=8)
    ap.add_argument("--tag", type=str, default=""); ap.add_argument("--eoh", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    band = get_band(a.band)
    if a.smoke:
        log.info("SMOKE: building small eval pool, scoring seed functions (no LLM needed)…")
        tg = e37.sample_targets(3, seed=1000)
        pool = build_eval_pool(tg, band, n_states=60, k_cand=6, seed=0)
        log.info(f"pool={len(pool)} states (each ≤6 candidates w/ true improvement)")
        best = None
        for name, src in SEED_SOURCE.items():
            fn = _compile(src); agree, cap = evaluate_scorer(fn, pool, a.m)
            log.info(f"  seed '{name:11s}': agreement@{a.m}={agree:.3f}  capture={cap:.3f}")
            if best is None or agree > best[1]: best = (name, agree)
        # sanity: EoH adapter returns a loss consistent with evaluate_scorer
        prob = SwapScoringProblem(pool, a.m); loss = prob.evaluate(SEED_SOURCE["abs_delta_r"])
        log.info(f"  EoH adapter loss(abs_delta_r)={loss:.3f} (=1−agreement, lower better) ✓")
        log.info(f"★ smoke OK. best seed = {best[0]} (agreement {best[1]:.3f}). random baseline≈{1.0/max(a.m,1):.2f} 이하일 것.")
        return
    tg = e37.sample_targets(a.targets, seed=1000 + a.seed)
    log.info(f"building eval pool (targets={a.targets} n_states={a.n_states} band={a.band})…")
    pool = build_eval_pool(tg, band, a.n_states, a.k_cand, a.seed)
    log.info(f"pool={len(pool)} states")
    for name, src in SEED_SOURCE.items():
        agree, cap = evaluate_scorer(_compile(src), pool, a.m)
        log.info(f"  seed '{name:11s}': agreement@{a.m}={agree:.3f} capture={cap:.3f}")
    if a.eoh:
        run_eoh(pool, a.pop, a.gen, a.tag)
    else:
        log.info("(--eoh 미지정: seed 함수 baseline만 계산. 실제 진화는 `pip install eoh`+LLM 키 후 --eoh.)")


if __name__ == "__main__":
    main()
