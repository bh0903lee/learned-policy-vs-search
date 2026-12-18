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


def get_band(bname):
    if bname in TB.BAND_DEFS: return TB.BAND_DEFS[bname]
    return (np.full(5, float(bname[1:]), np.float32), "worst")


def _cheap_feats(G, n, cands, fied, w0):
    m = G.number_of_edges()
    deg = dict(G.degree())
    d2 = sum(d*d for d in deg.values()); d3 = sum(d**3 for d in deg.values())
    mu = d2/(2*m); sig2 = max(d3/(2*m) - mu*mu, 1e-9)
    feats = []
    for (a, b, c, d) in cands:
        da, db, dc, dd = deg[a], deg[b], deg[c], deg[d]
        dr = (da-dc)*(dd-db)/(m*sig2)
        fa = fied[a] if fied is not None else 0.0; fb = fied[b] if fied is not None else 0.0
        fc = fied[c] if fied is not None else 0.0; fd = fied[d] if fied is not None else 0.0
        feats.append(dict(d_a=float(da), d_b=float(db), d_c=float(dc), d_d=float(dd), delta_r=float(dr),
                          fied_ab=abs(float(fa-fb)), fied_cd=abs(float(fc-fd)),
                          fied_prod=float((fa-fb)*(fc-fd)), worst_now=float(w0), n=float(n), m=float(m)))
    return feats


def build_eval_pool(targets, band, n_states, k_cand, seed, rollout_len=12):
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
            sw = take[int(np.argmax(impr))] if greedy_mode else rr.choice(take)
            base.apply_swap(G, sw); res = env.residuals(G)
        if len(pool) >= n_states: break
    return pool


def evaluate_scorer(score_fn, pool, m=3):
    hits = 0; caps = []; nst = 0
    for st in pool:
        feats, impr = st["feats"], st["impr"]
        if len(impr) < 2: continue
        try:
            scores = np.array([float(score_fn(f)) for f in feats], np.float32)
            if not np.all(np.isfinite(scores)): return (0.0, 0.0)
        except Exception:
            return (0.0, 0.0)
        pick = int(np.argmax(scores))
        topm = set(np.argsort(-impr)[:m].tolist())
        hits += int(pick in topm)
        best, worst = float(impr.max()), float(impr.min())
        caps.append((float(impr[pick]) - worst) / (best - worst + 1e-9))
        nst += 1
    if nst == 0: return (0.0, 0.0)
    return (hits/nst, float(np.mean(caps)))


SEED_SOURCE = {
    "random":      "def score(feat):\n    import random\n    return random.random()",
    "zero":        "def score(feat):\n    return 0.0",
    "abs_delta_r": "def score(feat):\n    return abs(feat['delta_r'])",
    "neg_delta_r": "def score(feat):\n    return -feat['delta_r']",
    "fied_gap":    "def score(feat):\n    return feat['fied_ab'] + feat['fied_cd']",
    "deg_spread":  "def score(feat):\n    return abs(feat['d_a']-feat['d_c']) + abs(feat['d_d']-feat['d_b'])",
}


def _compile(src):
    ns = {}; exec(src, ns); return ns["score"]


class SwapScoringProblem:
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
            return 1.0 - agree
        except Exception:
            return 1.0


def run_eoh(pool, pop, gen, tag):
    try:
        import eoh
        from eoh import eoh as eoh_run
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
        prob = SwapScoringProblem(pool, a.m); loss = prob.evaluate(SEED_SOURCE["abs_delta_r"])
        log.info(f"  EoH adapter loss(abs_delta_r)={loss:.3f} (=1−agreement, lower better) ✓")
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


if __name__ == "__main__":
    main()
