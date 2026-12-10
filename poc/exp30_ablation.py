"""
Experiment 30 (P2a): Component ablation of the exp26d swap policy.

Top-tier venues require quantifying what each design element contributes, not
just the final number. exp26d's win (+7.3 over fixed) bundles several ideas; this
experiment isolates them by turning each OFF and remeasuring the mean all-five
satisfaction over the 5 scenarios (vs the SAME fixed n_passes=5 baseline).

Ablation variants (each trained + evaluated identically except the toggled part)
  full          : Fiedler PE + bridge candidates + learned policy + forward-sweep
                  init   (= exp26d, the reference)
  no_fiedler_pe : drop the Laplacian/Fiedler positional encodings (K_PE=0) → the
                  GCN sees only local features and cannot read the global cut.
  no_bridge     : drop spectral-aware bridge candidate construction (FRAC_BRIDGE=0)
                  → candidates are purely random swaps; λ₂-raising moves are rare.
  random_policy : keep PE+bridge candidates but pick a swap UNIFORMLY at random
                  (no training) → isolates the value of the learned scorer.
  from_scratch  : initialise each episode from the Stage-1 WS graph only (skip the
                  Stage 2–6 forward sweep) → isolates the value of the
                  deterministic-pipeline warm start.

Each learned variant is trained from scratch under one fixed seed so the deltas
are comparable. The fixed baseline is computed once and shared.

Usage
-----
    python poc/exp30_ablation.py --smoke
    python poc/exp30_ablation.py --episodes 500 --trials 30 \
        2>&1 | tee poc/results/exp30_log.txt
"""

import argparse
import logging
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from chdgn import CHDGN, ConstraintSpec
from chdgn.metrics import compute_metrics
from chdgn.stages import (
    Stage1DegreeSequence, Stage2Clustering, Stage3PathLength,
    Stage4Community, Stage5SpectralGap, Stage6Assortativity,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("exp30")
logging.getLogger("chdgn").setLevel(logging.WARNING)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

N_NODES = 200
AVG_DEG = 6.0
DEGREE_SEQ = None   # ★exp_d5_48 warm-start control: when set (list[int]), make_spec injects it so every
                    # downstream SwapEnv warm-start uses this exact degree sequence (train + eval). None = default.
KEYS = ["clustering", "avg_path_length", "modularity", "spectral_gap", "assortativity"]
TOL = {"clustering": 0.05, "avg_path_length": 0.30, "modularity": 0.05,
       "spectral_gap": 0.03, "assortativity": 0.05}
SCENARIOS = {
    "A": dict(clustering=0.25, avg_path_length=3.70, modularity=0.55, spectral_gap=0.15, assortativity=-0.10),
    "B": dict(clustering=0.25, avg_path_length=3.70, modularity=0.55, spectral_gap=0.12, assortativity=-0.20),
    "C": dict(clustering=0.35, avg_path_length=3.80, modularity=0.60, spectral_gap=0.09, assortativity=+0.15),
    "D": dict(clustering=0.20, avg_path_length=3.40, modularity=0.52, spectral_gap=0.16, assortativity=+0.05),
    "E": dict(clustering=0.28, avg_path_length=3.70, modularity=0.57, spectral_gap=0.10, assortativity=-0.18),
}
STAGE_CLASSES = [Stage2Clustering, Stage3PathLength, Stage4Community,
                 Stage5SpectralGap, Stage6Assortativity]
STAGE_CFG = {"stage2": {"max_iterations": 30_000}, "stage5": {"max_iterations": 3_000}}

K_CANDIDATES = 32
T_SWAPS = 60
K_PE_DEFAULT = 6
FRAC_BRIDGE_DEFAULT = 0.5
EMB_DIM = 32
SOLVE_BONUS = 5.0
STEP_COST = 0.02
DEVICE = torch.device("cpu")
W_POT = np.array([1.0, 1.0, 1.0, 3.0, 1.0], dtype=np.float32)


@dataclass
class Ablation:
    name: str
    k_pe: int = K_PE_DEFAULT          # 0 → no Fiedler PE
    frac_bridge: float = FRAC_BRIDGE_DEFAULT   # 0 → no bridge candidates
    learned: bool = True              # False → random swap selection (no training)
    forward_sweep: bool = True        # False → start from Stage-1 WS only


VARIANTS = [
    Ablation("full"),
    Ablation("no_fiedler_pe", k_pe=0),
    Ablation("no_bridge", frac_bridge=0.0),
    Ablation("random_policy", learned=False),
    Ablation("from_scratch", forward_sweep=False),
]


def phi(res):
    return -float(np.average(np.abs(res), weights=W_POT))


def make_spec(params, n_nodes=None, avg_degree=None):
    # n_nodes/avg_degree default to module constants (N=200,⟨k⟩=6) for backward compat;
    # override to run the pipeline at other scales/degree regimes (ICLR P0 generalization).
    # ★DEGREE_SEQ (module global): if set, injected as the warm-start degree sequence (exp_d5_48).
    # params may also carry an explicit 'degree_seq' (takes precedence over the global).
    p = dict(params)
    dseq = p.pop("degree_seq", None)
    if dseq is None:
        dseq = DEGREE_SEQ
    return ConstraintSpec(n_nodes=n_nodes if n_nodes is not None else N_NODES,
                          avg_degree=avg_degree if avg_degree is not None else AVG_DEG,
                          tolerances=TOL, degree_seq=dseq, **p)


# ── features ──────────────────────────────────────────────────────────────────
def cheap_node_features(G):
    nodes = list(range(G.number_of_nodes()))
    deg = np.array([G.degree(n) for n in nodes], dtype=np.float32)
    clu = nx.clustering(G); clu = np.array([clu[n] for n in nodes], dtype=np.float32)
    tri = nx.triangles(G); tri = np.array([tri[n] for n in nodes], dtype=np.float32)
    and_ = np.zeros(len(nodes), dtype=np.float32)
    for i, n in enumerate(nodes):
        nbrs = list(G.neighbors(n))
        if nbrs:
            and_[i] = np.mean([G.degree(nb) for nb in nbrs])
    return np.stack([deg / max(deg.max(), 1.0), clu,
                     tri / max(tri.max(), 1.0), and_ / max(and_.max(), 1.0)], axis=1)


def laplacian_pe(G, n, k):
    if k <= 0 or G.number_of_edges() == 0:
        return np.zeros((n, max(k, 0)), dtype=np.float32)
    try:
        L = nx.normalized_laplacian_matrix(G, nodelist=range(n)).toarray().astype(np.float64)
        _, vecs = np.linalg.eigh(L)
        spec = vecs[:, 1:1 + min(k, n - 1)].astype(np.float32)
        if spec.shape[1] < k:
            spec = np.concatenate([spec, np.zeros((n, k - spec.shape[1]), np.float32)], axis=1)
        return spec
    except Exception:
        return np.zeros((n, k), dtype=np.float32)


def node_features_pe(G, n, k_pe, sign_flip=False, pe=None):
    base = cheap_node_features(G)
    if k_pe <= 0:
        return base
    if pe is None:
        pe = laplacian_pe(G, n, k_pe)
    if sign_flip and pe.shape[1] > 0:
        signs = np.random.choice([-1.0, 1.0], size=pe.shape[1]).astype(np.float32)
        pe = pe * signs[None, :]
    return np.concatenate([base, pe], axis=1)


def sample_candidates(G, k):
    edges = list(G.edges()); cands = []; tries = 0
    while len(cands) < k and tries < k * 8:
        tries += 1
        (a, b), (c, d) = random.choice(edges), random.choice(edges)
        if len({a, b, c, d}) < 4:
            continue
        if G.has_edge(a, d) or G.has_edge(c, b):
            continue
        cands.append((a, b, c, d))
    return cands


def sample_candidates_spectral(G, k, fiedler, frac_bridge):
    if frac_bridge <= 0 or fiedler is None or fiedler.size == 0:
        return sample_candidates(G, k)
    pos = fiedler >= 0
    edges = list(G.edges())
    pos_edges = [(u, v) for u, v in edges if pos[u] and pos[v]]
    neg_edges = [(u, v) for u, v in edges if (not pos[u]) and (not pos[v])]
    cands, seen = [], set()
    n_bridge = int(k * frac_bridge); tries = 0
    while len(cands) < n_bridge and pos_edges and neg_edges and tries < k * 10:
        tries += 1
        a, b = random.choice(pos_edges); c, d = random.choice(neg_edges)
        if len({a, b, c, d}) < 4 or G.has_edge(a, d) or G.has_edge(c, b):
            continue
        key = (a, b, c, d)
        if key in seen:
            continue
        seen.add(key); cands.append(key)
    cands += sample_candidates(G, k - len(cands))
    return cands[:k]


def candidates_for(G, n, abl):
    """Build candidate set + the fiedler vector reused for PE (if any)."""
    pe = laplacian_pe(G, n, max(abl.k_pe, 1))           # always need fiedler for bridges
    fied = pe[:, 0] if pe.shape[1] > 0 else None
    cands = sample_candidates_spectral(G, K_CANDIDATES, fied, abl.frac_bridge)
    pe_feat = pe[:, :abl.k_pe] if abl.k_pe > 0 else None
    return cands, pe_feat


def norm_adj(G, n):
    A = nx.to_scipy_sparse_array(G, nodelist=range(n), format="csr", dtype=np.float32)
    A = A + sp.eye(n, dtype=np.float32)
    d = np.asarray(A.sum(axis=1)).flatten()
    Dinv = sp.diags(1.0 / np.sqrt(np.maximum(d, 1e-8)))
    return torch.tensor((Dinv @ A @ Dinv).toarray(), device=DEVICE)


class SwapPolicy(nn.Module):
    def __init__(self, in_dim, emb=EMB_DIM, res_dim=5):
        super().__init__()
        self.w1 = nn.Linear(in_dim, emb); self.w2 = nn.Linear(emb, emb)
        self.scorer = nn.Sequential(nn.Linear(4 * emb + res_dim, 64), nn.ReLU(), nn.Linear(64, 1))
        self.value = nn.Sequential(nn.Linear(emb + res_dim, 64), nn.ReLU(), nn.Linear(64, 1))

    def encode(self, An, X):
        h = F.relu(self.w1(An @ X)); h = F.relu(self.w2(An @ h)); return h

    def score(self, h, cand, res):
        e = h[cand].reshape(cand.shape[0], -1)
        r = res.unsqueeze(0).expand(e.shape[0], -1)
        return self.scorer(torch.cat([e, r], dim=1)).squeeze(1)

    def baseline(self, h, res):
        return self.value(torch.cat([h.mean(dim=0), res], dim=0)).squeeze()


def apply_swap(G, swap):
    a, b, c, d = swap
    G.remove_edge(a, b); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, b)


class SwapEnv:
    def __init__(self, spec, forward_sweep=True):
        self.spec = spec; self.targets = spec.scalar_targets
        self.forward_sweep = forward_sweep; self._cache = {}

    def _start(self, seed):
        if seed in self._cache:
            return self._cache[seed].copy()
        random.seed(seed); np.random.seed(seed)
        G = Stage1DegreeSequence(self.spec, verbose=False).run()
        if self.forward_sweep:
            # ★general per-stage config from STAGE_CFG (keys 'stage2'..'stage6'); missing → stage defaults.
            # Backward-compatible: default STAGE_CFG has only stage2/stage5, so existing runs are unchanged.
            # exp_d5_48 sets caps for stage3/4/6 too, so heavy-tail warm-starts don't grind max-iterations.
            _skey = {Stage2Clustering: "stage2", Stage3PathLength: "stage3", Stage4Community: "stage4",
                     Stage5SpectralGap: "stage5", Stage6Assortativity: "stage6"}
            for StageCls in STAGE_CLASSES:
                G = StageCls(self.spec, **STAGE_CFG.get(_skey.get(StageCls, ""), {}), verbose=False).run(G)
        self._cache[seed] = G.copy(); return G

    def residuals(self, G):
        m = compute_metrics(G, KEYS)
        return np.array([(m[k] - self.targets[k]) / TOL[k] for k in KEYS], np.float32)

    def reset(self, seed):
        self.G = self._start(seed); self.res = self.residuals(self.G)
        return self.G, self.res


def train(abl, n_episodes, n_train_seeds, seed0=0, lr=1e-3, gamma=0.97):
    envs = {k: SwapEnv(make_spec(p), forward_sweep=abl.forward_sweep)
            for k, p in SCENARIOS.items()}
    in_dim = 4 + max(abl.k_pe, 0)
    policy = SwapPolicy(in_dim).to(DEVICE)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    seeds = [seed0 + i for i in range(n_train_seeds)]
    logger.info(f"  [{abl.name}] pre-building {len(SCENARIOS)}×{n_train_seeds} start-states ...")
    tc = time.time()
    for env in envs.values():
        for s in seeds:
            env._start(s)
    logger.info(f"  [{abl.name}] cache ready in {time.time()-tc:.0f}s; training {n_episodes} ep ...")
    scen_keys = list(SCENARIOS.keys()); history = []; t0 = time.time()
    for ep in range(n_episodes):
        sk = scen_keys[ep % len(scen_keys)]; env = envs[sk]
        G, res = env.reset(seeds[(ep // len(scen_keys)) % n_train_seeds]); G = G.copy()
        logps, values, rewards = [], [], []; n = G.number_of_nodes()
        for _t in range(T_SWAPS):
            cands, pe = candidates_for(G, n, abl)
            if not cands:
                break
            X = torch.tensor(node_features_pe(G, n, abl.k_pe, sign_flip=True, pe=pe), device=DEVICE)
            h = policy.encode(norm_adj(G, n), X)
            rest = torch.tensor(res, device=DEVICE)
            scores = policy.score(h, torch.tensor(cands, device=DEVICE).long(), rest)
            dist = torch.distributions.Categorical(logits=scores)
            idx = dist.sample()
            logps.append(dist.log_prob(idx)); values.append(policy.baseline(h, rest))
            pb = phi(res); apply_swap(G, cands[int(idx.item())]); res = env.residuals(G)
            r = (phi(res) - pb) - STEP_COST
            solved = bool(np.all(np.abs(res) <= 1.0))
            if solved:
                r += SOLVE_BONUS
            rewards.append(r)
            if solved:
                break
        returns, Gr = [], 0.0
        for r in reversed(rewards):
            Gr = r + gamma * Gr; returns.insert(0, Gr)
        returns = torch.tensor(returns, device=DEVICE); values_t = torch.stack(values)
        adv = returns - values_t.detach()
        if adv.numel() > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        loss = -(torch.stack(logps) * adv).sum() + 0.5 * F.smooth_l1_loss(values_t, returns)
        opt.zero_grad(); loss.backward(); opt.step()
        history.append({"episode": ep, "solved": int(bool(np.all(np.abs(res) <= 1.0)))})
        if ep % 50 == 0 or ep == n_episodes - 1:
            sr = np.mean([h["solved"] for h in history[-25:]]) * 100
            logger.info(f"  [{abl.name}] ep {ep:3d} last25 solve={sr:.0f}%  "
                        f"({time.time()-t0:.0f}s)")
    logger.info(f"  [{abl.name}] training done in {time.time()-t0:.0f}s")
    return policy


def eval_variant(abl, policy, spec, n_trials, seed0=10_000):
    env = SwapEnv(spec, forward_sweep=abl.forward_sweep); rows = []
    for t in range(n_trials):
        t0 = time.time(); G, res = env.reset(seed0 + t); G = G.copy(); n = G.number_of_nodes()
        for _t in range(T_SWAPS):
            cands, pe = candidates_for(G, n, abl)
            if not cands:
                break
            if abl.learned:
                with torch.no_grad():
                    X = torch.tensor(node_features_pe(G, n, abl.k_pe, sign_flip=False, pe=pe), device=DEVICE)
                    h = policy.encode(norm_adj(G, n), X)
                    scores = policy.score(h, torch.tensor(cands, device=DEVICE).long(),
                                          torch.tensor(res, device=DEVICE))
                    idx = int(scores.argmax().item())
            else:
                idx = random.randrange(len(cands))
            apply_swap(G, cands[idx]); res = env.residuals(G)
            if np.all(np.abs(res) <= 1.0):
                break
        rows.append({"trial": t, "elapsed": round(time.time() - t0, 2),
                     "overall_sat": int(np.all(np.abs(res) <= 1.0)),
                     "n_sat": int(np.sum(np.abs(res) <= 1.0))})
    return pd.DataFrame(rows)


def eval_fixed(spec, n_trials, seed0=10_000):
    rows = []
    for t in range(n_trials):
        random.seed(seed0 + t); np.random.seed(seed0 + t); t0 = time.time()
        G = CHDGN(spec, n_passes=5, verbose=False, stage_configs=STAGE_CFG).generate()
        m = compute_metrics(G, KEYS)
        res = np.array([(m[k] - spec.scalar_targets[k]) / TOL[k] for k in KEYS])
        rows.append({"trial": t, "elapsed": round(time.time() - t0, 2),
                     "overall_sat": int(np.all(np.abs(res) <= 1.0)),
                     "n_sat": int(np.sum(np.abs(res) <= 1.0))})
    return pd.DataFrame(rows)


def run(variants, n_episodes, n_trials, seed, n_train_seeds):
    logger.info("=" * 72)
    logger.info("Experiment 30 (P2a): component ablation vs fixed n_passes=5")
    logger.info(f"  variants={[v.name for v in variants]}  episodes={n_episodes}  "
                f"trials={n_trials}  seed={seed}")
    logger.info("=" * 72)

    # fixed baseline (shared, computed once per scenario)
    logger.info("\n[fixed baseline] n_passes=5 ...")
    fixed_sat = {}
    for sk, params in SCENARIOS.items():
        df = eval_fixed(make_spec(params), n_trials, seed0=10_000)
        fixed_sat[sk] = float(df["overall_sat"].mean() * 100)
    fixed_mean = float(np.mean(list(fixed_sat.values())))
    logger.info(f"  fixed per-scenario: {fixed_sat}  mean={fixed_mean:.1f}%")

    rows = []
    for abl in variants:
        torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
        logger.info(f"\n── variant: {abl.name} "
                    f"(k_pe={abl.k_pe}, frac_bridge={abl.frac_bridge}, "
                    f"learned={abl.learned}, fwd_sweep={abl.forward_sweep}) ──")
        policy = None
        if abl.learned:
            policy = train(abl, n_episodes=n_episodes, n_train_seeds=n_train_seeds,
                           seed0=seed * 1000)
        per_scen = {}
        for sk, params in SCENARIOS.items():
            d = eval_variant(abl, policy, make_spec(params), n_trials, seed0=10_000)
            per_scen[sk] = float(d["overall_sat"].mean() * 100)
        mean_sat = float(np.mean(list(per_scen.values())))
        row = {"variant": abl.name, **{f"sat_{k}": round(v, 1) for k, v in per_scen.items()},
               "mean_sat": round(mean_sat, 1), "fixed_mean": round(fixed_mean, 1),
               "delta_vs_fixed": round(mean_sat - fixed_mean, 1)}
        rows.append(row)
        logger.info(f"  [{abl.name}] mean_sat={mean_sat:.1f}%  vs fixed {fixed_mean:.1f}%  "
                    f"Δ={mean_sat - fixed_mean:+.1f}  per-scen={per_scen}")

    df = pd.DataFrame(rows)
    # contribution of each component = full - ablated (drop in mean_sat when removed)
    full_mean = df[df["variant"] == "full"]["mean_sat"].iloc[0] if "full" in df["variant"].values else np.nan
    df["drop_vs_full"] = round(full_mean, 1) - df["mean_sat"]
    df.to_csv(RESULTS_DIR / "exp30_ablation_summary.csv", index=False)

    logger.info("\n" + "=" * 72)
    logger.info("FINAL — ablation (mean all-5 satisfaction over scenarios A–E)")
    logger.info("=" * 72)
    logger.info(f"  {'variant':<16}{'mean_sat':>9}{'Δ vs fixed':>12}{'drop vs full':>14}")
    logger.info("  " + "─" * 50)
    for _, r in df.iterrows():
        logger.info(f"  {r['variant']:<16}{r['mean_sat']:>8.1f}%{r['delta_vs_fixed']:>+11.1f}"
                    f"{r['drop_vs_full']:>+13.1f}")
    logger.info(f"\n  fixed n_passes=5 baseline mean = {fixed_mean:.1f}%")
    logger.info("\nDone.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-seeds", type=int, default=12)
    ap.add_argument("--variants", type=str, nargs="+", default=None,
                    help="subset of variant names; default = all")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    variants = VARIANTS
    if args.variants:
        variants = [v for v in VARIANTS if v.name in args.variants]
    if args.smoke:
        args.episodes = 12; args.trials = 3; args.train_seeds = 3
        variants = [Ablation("full"), Ablation("no_fiedler_pe", k_pe=0),
                    Ablation("random_policy", learned=False)]

    run(variants, args.episodes, args.trials, args.seed, args.train_seeds)


if __name__ == "__main__":
    main()
