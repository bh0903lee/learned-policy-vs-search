"""
Experiment 28: Held-out generalization on random targets (train/test split)

The exp26 swap policy uses a TARGET-AGNOSTIC residual state, so it can in
principle handle any target tuple, not just the 5 hand-picked scenarios. This
experiment tests that claim rigorously: train the policy (exp26d architecture:
Fiedler PE + bridge candidate sampling) on a TRAIN set of N random feasible
targets, then evaluate on a DISJOINT TEST set of held-out random targets it
NEVER saw during training. Compare to the fixed n_passes=5 baseline on the same
held-out targets.

If the learned policy matches/beats fixed on UNSEEN targets, that is the strong
ML-generalization claim a top-tier venue wants ("learns a transferable
constraint-correction policy", not "fits 5 points").

Targets are sampled feasibly (metrics read off random graphs; exp27 method).
The trained policy is checkpointed to results/exp28_policy.pt.

Motivation
----------
CHDGN's stages each optimize ONE metric in isolation, which is exactly why they
interfere (Stage 4 raises C, Stage 6 perturbs λ₂). A single degree-preserving
double-edge swap changes ALL FIVE metrics at once. A policy that *sees all five
residuals* and scores swaps by their JOINT effect can navigate trade-offs a
per-metric greedy cannot — attacking interference at the swap level rather than
brute-forcing it with n_passes.

Why this can beat greedy where exp09/11/15 failed
-------------------------------------------------
  • Multi-objective, not single-metric → genuine room over per-metric greedy.
  • DENSE potential-based reward (Δ mean|residual| every swap) → no zero-gradient.
  • Tractable: ONE swap + ONE metric eval ≈ 0.07s (the expensive part of the
    stages is doing *thousands* of swaps; here the policy picks them one at a time).

Formulation
-----------
  State   : GNN node embeddings (cheap features → 2-layer GCN) + 5-dim residual.
  Action  : sample K=32 candidate degree-preserving double-edge swaps; the policy
            scores each from the 4 endpoint embeddings + global residual; softmax
            → categorical sample. Degree sequence is exactly preserved.
  Reward  : Φ(s')-Φ(s),  Φ = -mean_i |residual_i|   (+ solve bonus, - step cost)
  Episode : start from a CHDGN forward-sweep graph; up to T swaps.

Agent : 2-layer GCN encoder + swap-scorer MLP, trained with REINFORCE + baseline.
Baseline: CHDGN(n_passes=5) on the same scenario/seeds (from exp25 helpers).

Usage
-----
    python poc/exp26_joint_swap_policy.py 2>&1 | tee poc/results/exp26_log.txt
"""

import logging
import random
import sys
import time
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
logging.getLogger("chdgn").setLevel(logging.WARNING)

RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

N_NODES = 200
AVG_DEG = 6.0
KEYS = ["clustering", "avg_path_length", "modularity", "spectral_gap", "assortativity"]
TOL = {
    "clustering": 0.05, "avg_path_length": 0.30, "modularity": 0.05,
    "spectral_gap": 0.03, "assortativity": 0.05,
}
# exp28: instead of 5 hand-picked scenarios, the policy is trained on a TRAIN set
# of random feasible targets and evaluated on a DISJOINT TEST set — a true held-out
# generalization test. The residual state is target-agnostic, so one policy can
# handle arbitrary targets; the claim is that it generalizes to UNSEEN targets.
N_TRAIN_TARGETS = 40
N_TEST_TARGETS  = 40
K_WS = 6
STAGE_CLASSES = [
    Stage2Clustering, Stage3PathLength, Stage4Community,
    Stage5SpectralGap, Stage6Assortativity,
]
STAGE_CFG = {"stage2": {"max_iterations": 30_000}, "stage5": {"max_iterations": 3_000}}

K_CANDIDATES = 32
T_SWAPS = 60            # (from exp26b) larger swap budget
K_PE = 6               # exp26d: 6 Laplacian eigenvectors as PE (was 4); 1st = Fiedler
FRAC_BRIDGE = 0.5      # exp26d: fraction of candidates built as Fiedler bridge swaps
EMB_DIM = 32
SOLVE_BONUS = 5.0
STEP_COST = 0.02
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# exp26b fix ②: upweight the spectral_gap (λ₂) residual in the reward potential,
# so the policy is paid more for closing the λ₂ gap (the D bottleneck).
# KEYS order: [clustering, avg_path_length, modularity, spectral_gap, assortativity]
W_POT = np.array([1.0, 1.0, 1.0, 3.0, 1.0], dtype=np.float32)


def phi(res: np.ndarray) -> float:
    """Weighted potential: -weighted mean |residual| (λ₂ weighted 3x)."""
    return -float(np.average(np.abs(res), weights=W_POT))


def make_spec(params):
    return ConstraintSpec(n_nodes=N_NODES, avg_degree=AVG_DEG, tolerances=TOL, **params)


# ── Feasible target sampling (exp27 method) ───────────────────────────────────
def _assort_biased_swaps(G, direction, n_swaps, rng):
    edges = list(G.edges())
    done = 0
    for _ in range(n_swaps * 6):
        if done >= n_swaps:
            break
        (a, b), (c, d) = rng.choice(edges), rng.choice(edges)
        if len({a, b, c, d}) < 4 or G.has_edge(a, c) or G.has_edge(b, d):
            continue
        da, db, dc, dd = G.degree(a), G.degree(b), G.degree(c), G.degree(d)
        cur = abs(da - db) + abs(dc - dd)
        new = abs(da - dc) + abs(db - dd)
        improve = (new < cur) if direction > 0 else (new > cur)
        if improve:
            G.remove_edge(a, b); G.remove_edge(c, d)
            G.add_edge(a, c); G.add_edge(b, d)
            edges = list(G.edges()); done += 1
    return G


def sample_feasible_target(seed):
    """One feasible target tuple = metrics of a random diverse graph (exp27)."""
    rng = np.random.default_rng(seed)
    random.seed(seed)
    p = float(rng.uniform(0.05, 0.60))
    G = nx.watts_strogatz_graph(N_NODES, K_WS, p, seed=seed)
    if not nx.is_connected(G):
        G = nx.watts_strogatz_graph(N_NODES, K_WS, max(0.1, p), seed=seed + 99991)
    direction = rng.choice([-1, 0, 1])
    if direction != 0:
        G = _assort_biased_swaps(G, direction, int(rng.integers(40, 160)), rng)
    m = compute_metrics(G, KEYS)
    if any(np.isnan(m[k]) for k in KEYS):
        return None
    return {k: float(m[k]) for k in KEYS}


def sample_target_set(n, seed_start):
    """Sample n feasible targets; returns (list_of_target_dicts, next_seed)."""
    targets, s = [], seed_start
    while len(targets) < n:
        t = sample_feasible_target(s); s += 1
        if t is not None:
            targets.append(t)
    return targets, s


# ── Cheap node features (no betweenness) ──────────────────────────────────────
def cheap_node_features(G: nx.Graph) -> np.ndarray:
    nodes = list(range(G.number_of_nodes()))
    deg = np.array([G.degree(n) for n in nodes], dtype=np.float32)
    clu = nx.clustering(G)
    clu = np.array([clu[n] for n in nodes], dtype=np.float32)
    tri = nx.triangles(G)
    tri = np.array([tri[n] for n in nodes], dtype=np.float32)
    and_ = np.zeros(len(nodes), dtype=np.float32)
    for i, n in enumerate(nodes):
        nbrs = list(G.neighbors(n))
        if nbrs:
            and_[i] = np.mean([G.degree(nb) for nb in nbrs])
    X = np.stack([
        deg / max(deg.max(), 1.0),
        clu,
        tri / max(tri.max(), 1.0),
        and_ / max(and_.max(), 1.0),
    ], axis=1)
    return X  # (N, 4)


def laplacian_pe(G: nx.Graph, n: int, k: int) -> np.ndarray:
    """k smallest non-trivial normalized-Laplacian eigenvectors (1st = Fiedler).

    These are GLOBAL spectral positional encodings: column j gives each node's
    coordinate along eigenvector j, so the policy can read which side of the
    Fiedler partition a node sits on — the information a local GCN lacks.
    """
    if G.number_of_edges() == 0:
        return np.zeros((n, k), dtype=np.float32)
    try:
        L = nx.normalized_laplacian_matrix(G, nodelist=range(n)).toarray().astype(np.float64)
        _, vecs = np.linalg.eigh(L)          # ascending eigenvalues
        spec = vecs[:, 1:1 + min(k, n - 1)].astype(np.float32)  # skip constant vec
        if spec.shape[1] < k:
            spec = np.concatenate(
                [spec, np.zeros((n, k - spec.shape[1]), dtype=np.float32)], axis=1)
        return spec
    except Exception:
        return np.zeros((n, k), dtype=np.float32)


def node_features_pe(G: nx.Graph, n: int, sign_flip: bool = False,
                     pe: np.ndarray | None = None) -> np.ndarray:
    """Cheap local features (N,4) concatenated with k Fiedler PE columns (N,K_PE).

    sign_flip: randomly negate each PE column (Laplacian eigenvectors have an
    arbitrary global sign; flipping during training makes the policy invariant).
    pe: optional precomputed Laplacian PE (avoids recomputing eigh per step).
    """
    base = cheap_node_features(G)            # (N, 4)
    if pe is None:
        pe = laplacian_pe(G, n, K_PE)        # (N, K_PE)
    if sign_flip:
        signs = np.random.choice([-1.0, 1.0], size=pe.shape[1]).astype(np.float32)
        pe = pe * signs[None, :]
    return np.concatenate([base, pe], axis=1)  # (N, 4 + K_PE)


def sample_candidates_spectral(G: nx.Graph, k: int, fiedler: np.ndarray,
                               frac_bridge: float = FRAC_BRIDGE) -> list[tuple]:
    """Mix of random swaps and Fiedler bridge-creating swaps.

    A bridge swap takes an intra-(+) edge (a,b) and an intra-(−) edge (c,d) and
    swaps them to (a,d),(c,b) — two edges that now cross the Fiedler partition,
    which raises λ₂. Degrees are preserved. The policy still scores/chooses; this
    only guarantees λ₂-raising moves are present in the candidate set.
    """
    pos = fiedler >= 0
    edges = list(G.edges())
    pos_edges = [(u, v) for u, v in edges if pos[u] and pos[v]]
    neg_edges = [(u, v) for u, v in edges if (not pos[u]) and (not pos[v])]

    cands, seen = [], set()
    n_bridge = int(k * frac_bridge)
    tries = 0
    while len(cands) < n_bridge and pos_edges and neg_edges and tries < k * 10:
        tries += 1
        a, b = random.choice(pos_edges)
        c, d = random.choice(neg_edges)
        if len({a, b, c, d}) < 4:
            continue
        if G.has_edge(a, d) or G.has_edge(c, b):
            continue
        key = (a, b, c, d)
        if key in seen:
            continue
        seen.add(key)
        cands.append(key)
    # fill the remainder with ordinary random candidates
    cands += sample_candidates(G, k - len(cands))
    return cands[:k]


def norm_adj(G: nx.Graph, n: int) -> torch.Tensor:
    """Symmetric normalized adjacency  D^-1/2 (A+I) D^-1/2  as dense tensor."""
    A = nx.to_scipy_sparse_array(G, nodelist=range(n), format="csr", dtype=np.float32)
    A = A + sp.eye(n, dtype=np.float32)
    d = np.asarray(A.sum(axis=1)).flatten()
    dinv = 1.0 / np.sqrt(np.maximum(d, 1e-8))
    Dinv = sp.diags(dinv)
    An = (Dinv @ A @ Dinv).toarray()
    return torch.tensor(An, device=DEVICE)


# ── Policy: 2-layer GCN encoder + swap scorer ─────────────────────────────────
class SwapPolicy(nn.Module):
    def __init__(self, in_dim=4 + K_PE, emb=EMB_DIM, res_dim=5):
        super().__init__()
        self.w1 = nn.Linear(in_dim, emb)
        self.w2 = nn.Linear(emb, emb)
        # scorer: 4 endpoint embeddings + global residual → score
        self.scorer = nn.Sequential(
            nn.Linear(4 * emb + res_dim, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )
        # value head (baseline) from mean-pooled embedding + residual
        self.value = nn.Sequential(
            nn.Linear(emb + res_dim, 64), nn.ReLU(), nn.Linear(64, 1),
        )

    def encode(self, An, X):
        h = F.relu(self.w1(An @ X))
        h = F.relu(self.w2(An @ h))
        return h  # (N, emb)

    def score(self, h, cand, res):
        # cand: (K,4) long endpoint indices; res: (5,)
        e = h[cand]                      # (K,4,emb)
        e = e.reshape(e.shape[0], -1)    # (K,4*emb)
        r = res.unsqueeze(0).expand(e.shape[0], -1)
        return self.scorer(torch.cat([e, r], dim=1)).squeeze(1)  # (K,)

    def baseline(self, h, res):
        pooled = h.mean(dim=0)
        return self.value(torch.cat([pooled, res], dim=0)).squeeze()


# ── Candidate swaps (degree-preserving) ───────────────────────────────────────
def sample_candidates(G: nx.Graph, k: int) -> list[tuple]:
    """Sample up to k valid double-edge swaps: edges (a,b),(c,d) -> (a,d),(c,b)."""
    edges = list(G.edges())
    cands = []
    tries = 0
    while len(cands) < k and tries < k * 8:
        tries += 1
        (a, b), (c, d) = random.choice(edges), random.choice(edges)
        if len({a, b, c, d}) < 4:
            continue
        # swap to (a,d),(c,b) — preserves degrees
        if G.has_edge(a, d) or G.has_edge(c, b):
            continue
        cands.append((a, b, c, d))
    return cands


def apply_swap(G: nx.Graph, swap: tuple):
    a, b, c, d = swap
    G.remove_edge(a, b); G.remove_edge(c, d)
    G.add_edge(a, d); G.add_edge(c, b)


# ── Environment ───────────────────────────────────────────────────────────────
class SwapEnv:
    def __init__(self, spec):
        self.spec = spec
        self.targets = spec.scalar_targets
        self._cache = {}

    def _forward_sweep(self, seed):
        if seed in self._cache:
            return self._cache[seed].copy()
        random.seed(seed); np.random.seed(seed)
        G = Stage1DegreeSequence(self.spec, verbose=False).run()
        cfgmap = {Stage2Clustering: STAGE_CFG.get("stage2", {}),
                  Stage5SpectralGap: STAGE_CFG.get("stage5", {})}
        for StageCls in STAGE_CLASSES:
            G = StageCls(self.spec, **cfgmap.get(StageCls, {}), verbose=False).run(G)
        self._cache[seed] = G.copy()
        return G

    def residuals(self, G):
        m = compute_metrics(G, KEYS)
        return np.array([(m[k] - self.targets[k]) / TOL[k] for k in KEYS], np.float32)

    def reset(self, seed):
        self.G = self._forward_sweep(seed)
        self.res = self.residuals(self.G)
        return self.G, self.res


# ── REINFORCE training ────────────────────────────────────────────────────────
def train(train_targets, n_episodes=600, lr=1e-3, gamma=0.97):
    """One policy trained on a MIX of TRAIN targets (target-agnostic residual state)."""
    envs = [SwapEnv(make_spec(t)) for t in train_targets]
    policy = SwapPolicy().to(DEVICE)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)

    n_t = len(train_targets)
    logger.info(f"  Pre-building {n_t} cached train start-states ...")
    tcache = time.time()
    for i, env in enumerate(envs):
        env._forward_sweep(i)               # one cached start-state per train target
    logger.info(f"  Cache ready in {time.time()-tcache:.0f}s. Training {n_episodes} episodes ...")

    history = []
    t0 = time.time()
    for ep in range(n_episodes):
        ti = ep % n_t
        env = envs[ti]
        G, res = env.reset(ti)
        G = G.copy()
        sk = f"T{ti}"
        logps, values, rewards = [], [], []
        n = G.number_of_nodes()
        for _t in range(T_SWAPS):
            pe = laplacian_pe(G, n, K_PE)
            cands = sample_candidates_spectral(G, K_CANDIDATES, pe[:, 0])
            if not cands:
                break
            X = torch.tensor(node_features_pe(G, n, sign_flip=True, pe=pe), device=DEVICE)
            An = norm_adj(G, n)
            h = policy.encode(An, X)
            rest = torch.tensor(res, device=DEVICE)
            ct = torch.tensor(cands, device=DEVICE).long()
            scores = policy.score(h, ct, rest)
            dist = torch.distributions.Categorical(logits=scores)
            idx = dist.sample()
            logps.append(dist.log_prob(idx))
            values.append(policy.baseline(h, rest))

            phi_before = phi(res)
            apply_swap(G, cands[int(idx.item())])
            res = env.residuals(G)
            phi_after = phi(res)
            r = (phi_after - phi_before) - STEP_COST
            solved = bool(np.all(np.abs(res) <= 1.0))
            if solved:
                r += SOLVE_BONUS
            rewards.append(r)
            if solved:
                break

        # Returns + REINFORCE with value baseline
        returns, G_ret = [], 0.0
        for r in reversed(rewards):
            G_ret = r + gamma * G_ret
            returns.insert(0, G_ret)
        returns = torch.tensor(returns, device=DEVICE)
        values_t = torch.stack(values)
        adv = returns - values_t.detach()
        if adv.numel() > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        pol_loss = -(torch.stack(logps) * adv).sum()
        val_loss = F.smooth_l1_loss(values_t, returns)
        loss = pol_loss + 0.5 * val_loss
        opt.zero_grad(); loss.backward(); opt.step()

        solved = bool(np.all(np.abs(res) <= 1.0))
        history.append({"episode": ep, "scenario": sk,
                        "ep_reward": round(float(np.sum(rewards)), 3),
                        "steps": len(rewards), "solved": int(solved),
                        "final_meanres": round(float(np.mean(np.abs(res))), 3)})
        if ep % 25 == 0 or ep == n_episodes - 1:
            recent = history[-25:]
            sr = np.mean([h["solved"] for h in recent]) * 100
            mr = np.mean([h["final_meanres"] for h in recent])
            logger.info(f"  ep {ep:3d} [{sk}]  reward={np.sum(rewards):6.2f} steps={len(rewards):2d} "
                        f"solved={solved} meanres={np.mean(np.abs(res)):.2f}  "
                        f"| last25: solve={sr:.0f}% meanres={mr:.2f}")
    logger.info(f"  Training done in {time.time()-t0:.0f}s")
    return policy, envs, pd.DataFrame(history)


def eval_policy(policy, env, spec, n_trials=30, seed0=10_000):
    rows = []
    for t in range(n_trials):
        t0 = time.time()
        G, res = env.reset(seed0 + t); G = G.copy()
        n = G.number_of_nodes()
        for _t in range(T_SWAPS):
            pe = laplacian_pe(G, n, K_PE)
            cands = sample_candidates_spectral(G, K_CANDIDATES, pe[:, 0])
            if not cands:
                break
            with torch.no_grad():
                X = torch.tensor(node_features_pe(G, n, sign_flip=False, pe=pe), device=DEVICE)
                h = policy.encode(norm_adj(G, n), X)
                scores = policy.score(h, torch.tensor(cands, device=DEVICE).long(),
                                      torch.tensor(res, device=DEVICE))
                idx = int(scores.argmax().item())
            apply_swap(G, cands[idx])
            res = env.residuals(G)
            if np.all(np.abs(res) <= 1.0):
                break
        m = compute_metrics(G, KEYS)
        rows.append({"trial": t, "elapsed": round(time.time() - t0, 2),
                     "overall_sat": int(np.all(np.abs(res) <= 1.0)),
                     "n_sat": int(np.sum(np.abs(res) <= 1.0)),
                     **{f"{k[:3]}_ach": round(m[k], 4) for k in KEYS}})
    return pd.DataFrame(rows)


def eval_fixed(spec, n_trials=30, seed0=10_000):
    """Baseline: fixed n_passes=5 scheduler, same capped stages, same held-out seeds."""
    rows = []
    for t in range(n_trials):
        random.seed(seed0 + t); np.random.seed(seed0 + t)
        t0 = time.time()
        G = CHDGN(spec, n_passes=5, verbose=False, stage_configs=STAGE_CFG).generate()
        m = compute_metrics(G, KEYS)
        res = np.array([(m[k] - spec.scalar_targets[k]) / TOL[k] for k in KEYS])
        rows.append({"trial": t, "elapsed": round(time.time() - t0, 2),
                     "overall_sat": int(np.all(np.abs(res) <= 1.0)),
                     "n_sat": int(np.sum(np.abs(res) <= 1.0)),
                     **{f"{k[:3]}_ach": round(m[k], 4) for k in KEYS}})
    return pd.DataFrame(rows)


def main(n_episodes=600):
    logger.info("=" * 70)
    logger.info("Experiment 28: Held-out generalization on random targets (train/test)")
    logger.info(f"  Device={DEVICE}, N={N_NODES}, T={T_SWAPS}, K_PE={K_PE}")
    logger.info(f"  {N_TRAIN_TARGETS} train targets, {N_TEST_TARGETS} held-out test targets")
    logger.info("=" * 70)

    # ── sample disjoint train / test feasible targets ─────────────────────────
    logger.info("\n[1] Sampling disjoint train/test feasible targets ...")
    train_targets, next_seed = sample_target_set(N_TRAIN_TARGETS, seed_start=0)
    test_targets,  _ = sample_target_set(N_TEST_TARGETS, seed_start=next_seed + 5000)
    pd.DataFrame(train_targets).to_csv(RESULTS_DIR / "exp28_train_targets.csv", index=False)
    pd.DataFrame(test_targets).to_csv(RESULTS_DIR / "exp28_test_targets.csv", index=False)

    # ── train on TRAIN targets only ───────────────────────────────────────────
    logger.info(f"\n[2] Training policy on {N_TRAIN_TARGETS} TRAIN targets ...")
    policy, _envs, hist = train(train_targets, n_episodes=n_episodes)
    hist.to_csv(RESULTS_DIR / "exp28_training_history.csv", index=False)
    torch.save(policy.state_dict(), RESULTS_DIR / "exp28_policy.pt")
    logger.info(f"  Saved checkpoint → exp28_policy.pt")

    # ── evaluate LEARNED vs FIXED on held-out TEST targets (1 trial each) ──────
    logger.info(f"\n[3] Evaluating on {N_TEST_TARGETS} HELD-OUT test targets ...")
    learned_rows, fixed_rows = [], []
    for i, target in enumerate(test_targets):
        spec = make_spec(target)
        env = SwapEnv(spec)
        dl = eval_policy(policy, env, spec, n_trials=1, seed0=50_000 + i)
        df = eval_fixed(spec, n_trials=1, seed0=50_000 + i)
        dl["target_id"] = i; df["target_id"] = i
        learned_rows.append(dl); fixed_rows.append(df)
        if (i + 1) % 10 == 0:
            ls = pd.concat(learned_rows)["overall_sat"].mean() * 100
            fs = pd.concat(fixed_rows)["overall_sat"].mean() * 100
            logger.info(f"  {i+1:2d}/{N_TEST_TARGETS}  learned={ls:.1f}%  fixed={fs:.1f}%")

    dl_all = pd.concat(learned_rows, ignore_index=True)
    df_all = pd.concat(fixed_rows, ignore_index=True)
    dl_all.to_csv(RESULTS_DIR / "exp28_eval_learned.csv", index=False)
    df_all.to_csv(RESULTS_DIR / "exp28_eval_fixed.csv", index=False)

    # ── report ────────────────────────────────────────────────────────────────
    L = dl_all["overall_sat"].mean() * 100
    Fx = df_all["overall_sat"].mean() * 100
    Ln = dl_all["n_sat"].mean()
    Fn = df_all["n_sat"].mean()
    logger.info("\n" + "=" * 70)
    logger.info("FINAL — held-out generalization (test targets NEVER seen in training)")
    logger.info("=" * 70)
    logger.info(f"  LEARNED policy : all-5 sat {L:.1f}%   mean n_sat {Ln:.2f}/5")
    logger.info(f"  FIXED n_passes=5: all-5 sat {Fx:.1f}%   mean n_sat {Fn:.2f}/5")
    logger.info(f"  Learned {'BEATS' if L > Fx else 'matches' if abs(L-Fx)<3 else 'trails'} "
                f"fixed by {L-Fx:+.1f} pts on UNSEEN targets.")
    logger.info("\nDone.")


if __name__ == "__main__":
    main()
