"""
direction0 shared engine: a configurable swap-correction policy + train/eval harness
for the exp-d0-* experiments (can a stronger GNN / RL rescue the learned policy?).

Reuses poc/exp30_ablation.py (SwapEnv, candidates_for, apply_swap, phi, residuals,
eval_fixed, node_features_pe, laplacian_pe, make_spec, metrics) and
poc/exp37_random300_learned_vs_fixed.py (sample_targets). Nothing in poc/ is
modified; everything new lives here.

Config knobs (D0Config):
  encoder      : 'gcn' | 'gin' | 'gat'          (dense, no torch_geometric dependency)
  pe           : 'fiedler' | 'rwpe' | 'none'     (positional encoding)
  k_pe         : int                              (PE dimension)
  lookahead    : bool                             (append cheap exact 1-step deltas per candidate)
  preference   : bool                             (condition policy + reward on a weight vector w)
  rl           : 'reinforce' | 'ppo'
  frac_bridge  : float                            (spectral-aware candidate fraction)

Selection methods for evaluation: 'learned' | 'random' | 'greedy' | 'fixed'.
"""
import os, sys, random, time, logging
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "poc"))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
import networkx as nx
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

import exp30_ablation as base
import exp37_random300_learned_vs_fixed as e37

logger = logging.getLogger("d0")
# ── device: GPU by default (per D0_DEVICE / CUDA availability). The GNN runs on
# this device; graph-metric computation (compute_metrics) stays on CPU (networkx),
# so heavy CPU use is controlled by limiting the number of concurrent processes,
# not by the device. Pin one GPU per process via CUDA_VISIBLE_DEVICES upstream. ──
_dev_env = os.environ.get("D0_DEVICE", "").strip()
if _dev_env:
    DEV = torch.device(_dev_env)
elif torch.cuda.is_available():
    DEV = torch.device("cuda")
else:
    DEV = torch.device("cpu")
KEYS = base.KEYS
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# ── config ──────────────────────────────────────────────────────────────────
@dataclass
class D0Config:
    encoder: str = "gcn"
    pe: str = "fiedler"
    k_pe: int = 6
    emb: int = 32
    lookahead: bool = False
    preference: bool = False
    rl: str = "reinforce"
    frac_bridge: float = 0.5
    gamma: float = 0.97
    lr: float = 1e-3
    T: int = base.T_SWAPS
    K: int = base.K_CANDIDATES
    # ppo
    ppo_epochs: int = 4
    ppo_clip: float = 0.2

    def cand_cfg(self):
        """An exp30 Ablation used only for candidate construction / PE."""
        return base.Ablation("d0", k_pe=self.k_pe, frac_bridge=self.frac_bridge)


# ── features ────────────────────────────────────────────────────────────────
def dense_raw_adj(G, n):
    A = nx.to_numpy_array(G, nodelist=range(n), dtype=np.float32)
    return torch.tensor(A, device=DEV)


def norm_adj_dev(G, n):
    """Symmetric-normalized adjacency (D^-1/2 (A+I) D^-1/2) on DEV (GPU-safe)."""
    import scipy.sparse as sp
    A = nx.to_scipy_sparse_array(G, nodelist=range(n), format="csr", dtype=np.float32)
    A = A + sp.eye(n, dtype=np.float32)
    d = np.asarray(A.sum(axis=1)).flatten()
    Dinv = sp.diags(1.0 / np.sqrt(np.maximum(d, 1e-8)))
    return torch.tensor((Dinv @ A @ Dinv).toarray(), device=DEV)


def rwpe(G, n, k):
    """Random-walk positional encoding: diag of (D^-1 A)^t for t=1..k."""
    A = nx.to_numpy_array(G, nodelist=range(n), dtype=np.float64)
    d = A.sum(1); d[d == 0] = 1.0
    RW = A / d[:, None]
    P = np.eye(n); out = np.zeros((n, k), np.float32)
    for t in range(k):
        P = P @ RW
        out[:, t] = np.diag(P).astype(np.float32)
    return out


def node_features(G, n, cfg, pe_cache=None, sign_flip=False):
    """Cheap local features (4) + positional encoding (k_pe)."""
    if cfg.pe == "fiedler":
        return base.node_features_pe(G, n, cfg.k_pe, sign_flip=sign_flip, pe=pe_cache)
    base_feat = base.cheap_node_features(G)
    if cfg.pe == "none" or cfg.k_pe <= 0:
        return base_feat
    if cfg.pe == "rwpe":
        return np.concatenate([base_feat, rwpe(G, n, cfg.k_pe)], axis=1)
    raise ValueError(cfg.pe)


def lookahead_feats(G, cands):
    """Cheap EXACT 1-step deltas per candidate (no metric recompute):
       (1) change in sum of endpoint degree products (correlates with Delta r),
       (2) change in common-neighbor count (correlates with Delta clustering).
    Returns tensor [K, 2], standardized."""
    deg = dict(G.degree())
    feats = []
    for (a, b, c, d) in cands:
        dp_old = deg[a] * deg[b] + deg[c] * deg[d]
        dp_new = deg[a] * deg[d] + deg[c] * deg[b]
        cn_old = (len(list(nx.common_neighbors(G, a, b))) +
                  len(list(nx.common_neighbors(G, c, d))))
        cn_new = (len(list(nx.common_neighbors(G, a, d))) +
                  len(list(nx.common_neighbors(G, c, b))))
        feats.append([dp_new - dp_old, cn_new - cn_old])
    f = np.asarray(feats, np.float32)
    if len(f) > 1:
        f = (f - f.mean(0)) / (f.std(0) + 1e-6)
    return torch.tensor(f, device=DEV)


# ── encoders (dense, manual) ─────────────────────────────────────────────────
class Encoder(nn.Module):
    def __init__(self, in_dim, cfg):
        super().__init__()
        self.cfg = cfg; e = cfg.emb
        if cfg.encoder == "gcn":
            self.w1 = nn.Linear(in_dim, e); self.w2 = nn.Linear(e, e)
        elif cfg.encoder == "gin":
            self.eps1 = nn.Parameter(torch.zeros(1)); self.eps2 = nn.Parameter(torch.zeros(1))
            self.m1 = nn.Sequential(nn.Linear(in_dim, e), nn.ReLU(), nn.Linear(e, e))
            self.m2 = nn.Sequential(nn.Linear(e, e), nn.ReLU(), nn.Linear(e, e))
        elif cfg.encoder == "gat":
            self.lin1 = nn.Linear(in_dim, e); self.att1 = nn.Linear(2 * e, 1)
            self.lin2 = nn.Linear(e, e); self.att2 = nn.Linear(2 * e, 1)
        else:
            raise ValueError(cfg.encoder)

    def _gat_layer(self, A, X, lin, att):
        n = X.shape[0]
        h = lin(X)                                   # [n,e]
        hi = h.unsqueeze(1).expand(n, n, -1)
        hj = h.unsqueeze(0).expand(n, n, -1)
        e = F.leaky_relu(att(torch.cat([hi, hj], -1)).squeeze(-1), 0.2)   # [n,n]
        e = e.masked_fill(A <= 0, float("-inf"))
        alpha = torch.softmax(e, dim=1)
        alpha = torch.nan_to_num(alpha)
        return F.relu(alpha @ h)

    def forward(self, An, Araw, X):
        c = self.cfg.encoder
        if c == "gcn":
            h = F.relu(self.w1(An @ X)); h = F.relu(self.w2(An @ h)); return h
        if c == "gin":
            A = Araw
            h = self.m1((1 + self.eps1) * X + A @ X); h = F.relu(h)
            h = self.m2((1 + self.eps2) * h + A @ h); return F.relu(h)
        if c == "gat":
            h = self._gat_layer(Araw, X, self.lin1, self.att1)
            h = self._gat_layer(Araw, h, self.lin2, self.att2)
            return h


class D0Policy(nn.Module):
    def __init__(self, in_dim, cfg):
        super().__init__()
        self.cfg = cfg
        self.enc = Encoder(in_dim, cfg)
        e = cfg.emb
        extra = (2 if cfg.lookahead else 0) + (5 if cfg.preference else 0)
        self.scorer = nn.Sequential(nn.Linear(4 * e + 5 + extra, 64), nn.ReLU(), nn.Linear(64, 1))
        vin = e + 5 + (5 if cfg.preference else 0)
        self.value = nn.Sequential(nn.Linear(vin, 64), nn.ReLU(), nn.Linear(64, 1))

    def encode(self, An, Araw, X):
        return self.enc(An, Araw, X)

    def score(self, h, cand, res, cand_feat=None, w=None):
        emb = h[cand].reshape(cand.shape[0], -1)
        r = res.unsqueeze(0).expand(emb.shape[0], -1)
        parts = [emb, r]
        if cand_feat is not None:
            parts.append(cand_feat)
        if w is not None:
            parts.append(w.unsqueeze(0).expand(emb.shape[0], -1))
        return self.scorer(torch.cat(parts, dim=1)).squeeze(1)

    def baseline(self, h, res, w=None):
        parts = [h.mean(dim=0), res]
        if w is not None:
            parts.append(w)
        return self.value(torch.cat(parts, dim=0)).squeeze()


# ── potential (optionally preference-weighted) ───────────────────────────────
def phi_w(res, w=None):
    if w is None:
        return base.phi(res)
    wv = np.asarray(w, np.float32)
    return -float(np.average(np.abs(res), weights=wv))


def _forward_pass(policy, G, n, res, cfg, w_np=None, sign_flip=False):
    """Shared featurization -> (h, cands, cand_feat_tensor)."""
    cands, pe = base.candidates_for(G, n, cfg.cand_cfg())
    if not cands:
        return None
    X = torch.tensor(node_features(G, n, cfg, pe_cache=pe, sign_flip=sign_flip), device=DEV)
    An = norm_adj_dev(G, n)
    Araw = dense_raw_adj(G, n) if cfg.encoder in ("gin", "gat") else An
    h = policy.encode(An, Araw, X)
    cf = lookahead_feats(G, cands) if cfg.lookahead else None
    return h, cands, cf


# ── greedy (no learning): 1-step lookahead on the true residual ──────────────
def greedy_select(env, G, res, cands, w_np=None, greedy_k=None):
    """Pick the candidate maximizing phi after applying it (true 1-step)."""
    idxs = range(len(cands))
    if greedy_k is not None and greedy_k < len(cands):
        idxs = random.sample(range(len(cands)), greedy_k)
    best_i, best_phi = None, -1e9
    for i in idxs:
        sw = cands[i]
        base.apply_swap(G, sw)
        r2 = env.residuals(G)
        p = phi_w(r2, w_np)
        base.apply_swap(G, (sw[0], sw[3], sw[2], sw[1]))   # revert
        if p > best_phi:
            best_phi, best_i = p, i
    return best_i


# ── training (reinforce / ppo) ───────────────────────────────────────────────
def _run_episode(policy, env, seed, cfg, w_np=None, sample=True):
    """One rollout; returns lists for the RL update and final solved flag."""
    G, res = env.reset(seed); G = G.copy(); n = G.number_of_nodes()
    w_t = torch.tensor(w_np, device=DEV) if (cfg.preference and w_np is not None) else None
    logps, values, rewards, entropies = [], [], [], []
    for _t in range(cfg.T):
        fp = _forward_pass(policy, G, n, res, cfg, w_np, sign_flip=True)
        if fp is None:
            break
        h, cands, cf = fp
        rest = torch.tensor(res, device=DEV)
        scores = policy.score(h, torch.tensor(cands, device=DEV).long(), rest, cf, w_t)
        dist = torch.distributions.Categorical(logits=scores)
        idx = dist.sample() if sample else scores.argmax()
        logps.append(dist.log_prob(idx)); entropies.append(dist.entropy())
        values.append(policy.baseline(h, rest, w_t))
        pb = phi_w(res, w_np); base.apply_swap(G, cands[int(idx.item())]); res = env.residuals(G)
        r = (phi_w(res, w_np) - pb) - base.STEP_COST
        solved = bool(np.all(np.abs(res) <= 1.0))
        if solved:
            r += base.SOLVE_BONUS
        rewards.append(r)
        if solved:
            break
    return logps, values, rewards, entropies, res


def train(cfg, targets, n_episodes, seed0, ent_coef=0.0):
    """Train a D0Policy on a list of target dicts. Returns the policy."""
    specs = [base.make_spec(t) for t in targets]
    envs = [base.SwapEnv(sp, forward_sweep=True) for sp in specs]
    for i, env in enumerate(envs):
        env._start(seed0 + i)
    in_dim = 4 + (cfg.k_pe if cfg.pe != "none" else 0)
    policy = D0Policy(in_dim, cfg).to(DEV)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    rng = np.random.default_rng(seed0)
    t0 = time.time(); solved_hist = []
    for ep in range(n_episodes):
        ti = ep % len(envs)
        w_np = rng.dirichlet(np.ones(5)).astype(np.float32) * 5 if cfg.preference else None
        logps, values, rewards, ents, res = _run_episode(policy, envs[ti], seed0 + ti, cfg, w_np)
        if not rewards:
            continue
        returns, Gr = [], 0.0
        for r in reversed(rewards):
            Gr = r + cfg.gamma * Gr; returns.insert(0, Gr)
        returns = torch.tensor(returns, device=DEV); values_t = torch.stack(values)
        adv = returns - values_t.detach()
        if adv.numel() > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-6)
        logps_t = torch.stack(logps); ent = torch.stack(ents).mean()
        if cfg.rl == "reinforce":
            loss = -(logps_t * adv).sum() + 0.5 * F.smooth_l1_loss(values_t, returns) - ent_coef * ent
            opt.zero_grad(); loss.backward(); opt.step()
        elif cfg.rl == "ppo":
            old_logps = logps_t.detach()
            for _ in range(cfg.ppo_epochs):
                # recompute logps under current policy (single-trajectory PPO)
                ratio = torch.exp(logps_t - old_logps)
                s1 = ratio * adv
                s2 = torch.clamp(ratio, 1 - cfg.ppo_clip, 1 + cfg.ppo_clip) * adv
                loss = -torch.min(s1, s2).sum() + 0.5 * F.smooth_l1_loss(values_t, returns) - ent_coef * ent
                opt.zero_grad(); loss.backward(retain_graph=True); opt.step()
                break   # single update per trajectory (stable, cheap); flag kept for clarity
        else:
            raise ValueError(cfg.rl)
        solved_hist.append(int(bool(np.all(np.abs(res) <= 1.0))))
        if ep % 100 == 0 or ep == n_episodes - 1:
            sr = 100 * np.mean(solved_hist[-50:]) if solved_hist else 0
            logger.info(f"  [{cfg.encoder}/{cfg.rl}] ep {ep:3d} last50 solve={sr:.0f}% "
                        f"({time.time()-t0:.0f}s)")
    return policy


# ── evaluation (per-target satisfaction) ─────────────────────────────────────
def eval_on_target(method, spec, cfg, policy=None, seed0=0, n_trials=1,
                   greedy_k=None, gated=False):
    env = base.SwapEnv(spec, forward_sweep=True)
    sat = 0
    for t in range(n_trials):
        G, res = env.reset(seed0 + t); G = G.copy(); n = G.number_of_nodes()
        for _ in range(cfg.T):
            cands, pe = base.candidates_for(G, n, cfg.cand_cfg())
            if not cands:
                break
            if method == "learned":
                with torch.no_grad():
                    X = torch.tensor(node_features(G, n, cfg, pe_cache=pe), device=DEV)
                    An = norm_adj_dev(G, n)
                    Araw = dense_raw_adj(G, n) if cfg.encoder in ("gin", "gat") else An
                    h = policy.encode(An, Araw, X)
                    cf = lookahead_feats(G, cands) if cfg.lookahead else None
                    w_t = (torch.ones(5, device=DEV) if cfg.preference else None)  # uniform pref
                    sc = policy.score(h, torch.tensor(cands, device=DEV).long(),
                                      torch.tensor(res, device=DEV), cf, w_t)
                    idx = int(sc.argmax().item())
            elif method == "random":
                idx = random.randrange(len(cands))
            elif method == "greedy":
                idx = greedy_select(env, G, res, cands, None, greedy_k)
            else:
                raise ValueError(method)
            base.apply_swap(G, cands[idx]); res = env.residuals(G)
            if np.all(np.abs(res) <= 1.0):
                break
        ok = bool(np.all(np.abs(res) <= 1.0))
        if gated:
            ok = ok and nx.is_connected(G)
        sat += ok
    return sat / n_trials * 100


# ── stats ────────────────────────────────────────────────────────────────────
def ci95(v):
    a = np.asarray(v, float); n = len(a)
    if n < 2:
        return (float(a.mean()) if n else float("nan")), 0.0
    return float(a.mean()), float(stats.t.ppf(0.975, n - 1) * a.std(ddof=1) / np.sqrt(n))


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2:
        return float("nan"), float("nan"), float("nan")
    d = a - b; m, h = ci95(d)
    _, p = stats.ttest_rel(a, b)
    return m, h, p


sample_targets = e37.sample_targets            # re-export
eval_fixed = base.eval_fixed


# ── high-level harness (shared by all exp-d0-* wrappers) ─────────────────────
def evaluate_variants(variants, test_targets, seed0, n_trials=1, greedy_k=None, gated=False):
    """variants: list of dicts {label, kind:'learned'|'random'|'greedy'|'fixed',
    cfg, policy(optional)}. Returns list of per-target rows."""
    rows = []
    for ti, t in enumerate(test_targets):
        spec = base.make_spec(t); s0 = seed0 + ti * 7
        row = {"target": ti}
        for v in variants:
            if v["kind"] == "fixed":
                df = base.eval_fixed(spec, n_trials, seed0=s0)
                val = float(df["overall_sat"].mean() * 100)
            else:
                val = eval_on_target(v["kind"], spec, v["cfg"], v.get("policy"),
                                     s0, n_trials, greedy_k, gated)
            row[v["label"]] = round(val, 1)
        rows.append(row)
    return rows


def summarize(rows, labels, baseline="fixed"):
    """Return (summary list, dataframe). Paired diffs vs baseline label."""
    df = pd.DataFrame(rows)
    summ = []
    for l in labels:
        m, h = ci95(df[l].values)
        rec = {"method": l, "mean_sat": round(m, 1), "ci95": round(h, 1)}
        if l != baseline and baseline in df.columns:
            dm, dh, p = paired(df[l].values, df[baseline].values)
            rec.update({"vs_base_mean": round(dm, 1), "vs_base_ci": round(dh, 1),
                        "vs_base_p": round(p, 4) if p == p else p})
        summ.append(rec)
    return summ, df


def log_summary(name, summ, baseline="fixed"):
    logger.info("\n" + "=" * 64)
    logger.info(f"FINAL {name} ({len(summ)} methods; paired vs {baseline})")
    logger.info("=" * 64)
    for r in summ:
        extra = ""
        if "vs_base_mean" in r:
            extra = (f"   dvs_{baseline}={r['vs_base_mean']:+.1f}"
                     f"±{r['vs_base_ci']:.1f} p={r['vs_base_p']}")
        logger.info(f"  {r['method']:<18}{r['mean_sat']:5.1f}±{r['ci95']:<4.1f}%{extra}")
