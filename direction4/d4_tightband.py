"""
direction4 shared: TIGHT-BAND training + evaluation, reusing direction0/d0_common.

A "band" here is a per-descriptor tolerance multiplier + a satisfaction criterion:
  factors[k] : the k-th descriptor is "within band" iff |res_k| <= factors[k]
               (res_k is already normalized by TOL_k, so factors<1 = tighter)
  crit       : "worst" -> satisfied iff max_k(|res_k|/factors_k) <= 1
               "mean"  -> satisfied iff mean_k(|res_k|/factors_k) <= 1

We re-implement d0_common's episode/train/eval loops with the band criterion in
place of the hard-coded |res|<=1.0, so the SAME warm start + policy machinery is
trained and judged at the tighter band. Everything else (features, encoders,
greedy, potential shaping) is reused verbatim from d0_common.
"""
import sys, time, logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "direction0"))
sys.path.insert(0, str(Path(__file__).parent.parent / "poc"))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
import numpy as np, torch, torch.nn.functional as F, networkx as nx
import exp30_ablation as base
import d0_common as d0
log = logging.getLogger("d4")
KEYS = base.KEYS; TOL = base.TOL; DEV = d0.DEV
# index order of KEYS: clustering, avg_path_length, modularity, spectral_gap, assortativity
_HARD = np.array([0.0, 0.0, 1.0, 1.0, 0.0])   # modularity + spectral_gap are the sticky ones

# ── band definitions (varied on purpose) ─────────────────────────────────────
def _uniform(f):  return np.full(5, f, np.float32)
def _hard(f):     # tighten only the hard descriptors (Q, lambda2); others stay at 1.0
    v = np.ones(5, np.float32); v[_HARD > 0] = f; return v

BAND_DEFS = {
    "u1.0":    (_uniform(1.0),  "worst"),   # baseline (standard tolerance)
    "u0.8":    (_uniform(0.8),  "worst"),
    "u0.6":    (_uniform(0.6),  "worst"),
    "u0.5":    (_uniform(0.5),  "worst"),
    "u0.4":    (_uniform(0.4),  "worst"),
    "u0.3":    (_uniform(0.3),  "worst"),
    "u0.2":    (_uniform(0.2),  "worst"),   # ← narrow
    "u0.15":   (_uniform(0.15), "worst"),
    "u0.1":    (_uniform(0.1),  "worst"),   # ← very narrow
    "u0.05":   (_uniform(0.05), "worst"),   # ← extreme
    "hard0.4": (_hard(0.4),     "worst"),   # only lambda2 & Q tightened to 0.4
    "mean0.5": (_uniform(0.5),  "mean"),    # all-around tight, averaged criterion
}

# fine uniform grid (wide → extreme narrow) for the unified sweep
FINE_BANDS = ["u1.0", "u0.8", "u0.6", "u0.4", "u0.3", "u0.2", "u0.15", "u0.1", "u0.05"]


def sat_band(res, band):
    factors, crit = band
    scaled = np.abs(np.asarray(res, np.float32)) / factors
    return bool((scaled.max() if crit == "worst" else scaled.mean()) <= 1.0)


# ── tight-band episode / train / eval (mirror of d0_common, band-parameterized) ─
def run_episode_band(policy, env, seed, cfg, band, w_np=None, sample=True):
    G, res = env.reset(seed); G = G.copy(); n = G.number_of_nodes()
    w_t = torch.tensor(w_np, device=DEV) if (cfg.preference and w_np is not None) else None
    logps, values, rewards, ents = [], [], [], []
    for _t in range(cfg.T):
        fp = d0._forward_pass(policy, G, n, res, cfg, w_np, sign_flip=True)
        if fp is None:
            break
        h, cands, cf = fp
        rest = torch.tensor(res, device=DEV)
        scores = policy.score(h, torch.tensor(cands, device=DEV).long(), rest, cf, w_t)
        dist = torch.distributions.Categorical(logits=scores)
        idx = dist.sample() if sample else scores.argmax()
        logps.append(dist.log_prob(idx)); ents.append(dist.entropy())
        values.append(policy.baseline(h, rest, w_t))
        pb = d0.phi_w(res, w_np); base.apply_swap(G, cands[int(idx.item())]); res = env.residuals(G)
        r = (d0.phi_w(res, w_np) - pb) - base.STEP_COST
        solved = sat_band(res, band)
        if solved:
            r += base.SOLVE_BONUS
        rewards.append(r)
        if solved:
            break
    return logps, values, rewards, ents, res


def train_band(cfg, targets, n_episodes, seed0, band, ent_coef=0.0, init_policy=None):
    specs = [base.make_spec(t) for t in targets]
    envs = [base.SwapEnv(sp, forward_sweep=True) for sp in specs]
    for i, env in enumerate(envs):
        env._start(seed0 + i)
    in_dim = 4 + (cfg.k_pe if cfg.pe != "none" else 0)
    policy = init_policy if init_policy is not None else d0.D0Policy(in_dim, cfg).to(DEV)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    rng = np.random.default_rng(seed0); t0 = time.time(); solved_hist = []
    for ep in range(n_episodes):
        ti = ep % len(envs)
        w_np = rng.dirichlet(np.ones(5)).astype(np.float32) * 5 if cfg.preference else None
        logps, values, rewards, ents, res = run_episode_band(policy, envs[ti], seed0 + ti, cfg, band, w_np)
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
            old = logps_t.detach()
            ratio = torch.exp(logps_t - old); s1 = ratio * adv
            s2 = torch.clamp(ratio, 1 - cfg.ppo_clip, 1 + cfg.ppo_clip) * adv
            loss = -torch.min(s1, s2).sum() + 0.5 * F.smooth_l1_loss(values_t, returns) - ent_coef * ent
            opt.zero_grad(); loss.backward(); opt.step()
        else:
            raise ValueError(cfg.rl)
        solved_hist.append(int(sat_band(res, band)))
        if ep % 100 == 0 or ep == n_episodes - 1:
            sr = 100 * np.mean(solved_hist[-50:]) if solved_hist else 0
            log.info(f"    [{cfg.encoder}/{cfg.rl}{'+ent' if ent_coef>0 else ''}] ep{ep} last50 band-solve={sr:.0f}% ({time.time()-t0:.0f}s)")
    return policy


def run_traj(method, spec, cfg, seed, greedy_k=None, policy=None):
    """Run the FULL swap budget (no early stop) and return the residual trajectory
    (list of 5-vectors, one per step incl. start). Since random/greedy trajectories
    are band-independent, one run yields satisfaction for ALL bands via sat_traj."""
    import random
    env = base.SwapEnv(spec, forward_sweep=True); G, res = env.reset(seed); G = G.copy(); n = G.number_of_nodes()
    traj = [res.copy()]
    for _ in range(cfg.T):
        cands, pe = base.candidates_for(G, n, cfg.cand_cfg())
        if not cands:
            break
        if method == "learned":
            with torch.no_grad():
                X = torch.tensor(d0.node_features(G, n, cfg, pe_cache=pe), device=DEV)
                An = d0.norm_adj_dev(G, n)
                Araw = d0.dense_raw_adj(G, n) if cfg.encoder in ("gin", "gat") else An
                h = policy.encode(An, Araw, X)
                cf = d0.lookahead_feats(G, cands) if cfg.lookahead else None
                w_t = (torch.ones(5, device=DEV) if cfg.preference else None)
                sc = policy.score(h, torch.tensor(cands, device=DEV).long(), torch.tensor(res, device=DEV), cf, w_t)
                idx = int(sc.argmax().item())
        elif method == "random":
            idx = random.randrange(len(cands))
        elif method == "greedy":
            idx = d0.greedy_select(env, G, res, cands, None, greedy_k)
        else:
            raise ValueError(method)
        base.apply_swap(G, cands[idx]); res = env.residuals(G); traj.append(res.copy())
    return traj


def sat_traj(traj, band):
    """Satisfied at this band iff any visited residual is within the band."""
    return any(sat_band(r, band) for r in traj)


def eval_band(method, spec, cfg, band, policy=None, seed0=0, n_trials=1, greedy_k=None):
    import random
    env = base.SwapEnv(spec, forward_sweep=True); sat = 0
    for t in range(n_trials):
        G, res = env.reset(seed0 + t); G = G.copy(); n = G.number_of_nodes()
        for _ in range(cfg.T):
            cands, pe = base.candidates_for(G, n, cfg.cand_cfg())
            if not cands:
                break
            if method == "learned":
                with torch.no_grad():
                    X = torch.tensor(d0.node_features(G, n, cfg, pe_cache=pe), device=DEV)
                    An = d0.norm_adj_dev(G, n)
                    Araw = d0.dense_raw_adj(G, n) if cfg.encoder in ("gin", "gat") else An
                    h = policy.encode(An, Araw, X)
                    cf = d0.lookahead_feats(G, cands) if cfg.lookahead else None
                    w_t = (torch.ones(5, device=DEV) if cfg.preference else None)
                    sc = policy.score(h, torch.tensor(cands, device=DEV).long(),
                                      torch.tensor(res, device=DEV), cf, w_t)
                    idx = int(sc.argmax().item())
            elif method == "random":
                idx = random.randrange(len(cands))
            elif method == "greedy":
                idx = d0.greedy_select(env, G, res, cands, None, greedy_k)
            else:
                raise ValueError(method)
            base.apply_swap(G, cands[idx]); res = env.residuals(G)
            if sat_band(res, band):
                break
        sat += sat_band(res, band)
    return sat / n_trials * 100
