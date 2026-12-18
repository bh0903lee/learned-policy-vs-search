import argparse, logging, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
import networkx as nx
import exp30_ablation as base, d0_common as d0
import exp37_random300_learned_vs_fixed as e37
import d4_tightband as TB
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-45")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
KEYS = base.KEYS; BANDS = list(TB.BAND_DEFS.keys())
U12 = ["u1.0", "u0.8", "u0.6", "u0.5", "u0.45", "u0.4", "u0.35", "u0.3", "u0.25", "u0.2", "u0.15", "u0.1"]


def _band(bname):
    return TB.BAND_DEFS[bname] if bname in TB.BAND_DEFS else (np.full(5, float(bname[1:]), np.float32), "worst")


class GINFiLM(nn.Module):
    def __init__(self, in_dim, hid=64, n_layers=3):
        super().__init__()
        self.inp = nn.Linear(in_dim, hid)
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, hid)) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(n_layers)])
        self.film = nn.Linear(5, 2 * hid)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)
        self.hid = hid

    def forward(self, X, A, tgt):
        h = self.inp(X)
        gamma, beta = self.film(tgt).chunk(2, dim=-1)
        gamma = 1.0 + torch.tanh(gamma); beta = torch.tanh(beta)
        for mlp, norm in zip(self.mlps, self.norms):
            agg = A @ h + h
            h = norm(F.relu(mlp(agg)))
            h = gamma * h + beta
        return h


class FactorizedPolicy(nn.Module):
    def __init__(self, hid=64):
        super().__init__()
        self.enc = GINFiLM(4, hid)
        self.h1 = nn.Sequential(nn.Linear(2 * hid, hid), nn.ReLU(), nn.Linear(hid, 1))
        self.h2 = nn.Sequential(nn.Linear(4 * hid, hid), nn.ReLU(), nn.Linear(hid, 1))
        self.val = nn.Sequential(nn.Linear(hid, hid), nn.ReLU(), nn.Linear(hid, 1))
        self.hid = hid

    def embed(self, X, A, tgt): return self.enc(X, A, tgt)

    def _edge_emb(self, h, edges):
        e = torch.as_tensor(np.asarray(edges, np.int64), device=h.device)
        return torch.cat([h[e[:, 0]], h[e[:, 1]]], dim=-1)


def _feats(G, n):
    x = np.nan_to_num(d0.node_features(G, n, d0.D0Config(encoder="gcn", pe="none")), nan=0.0, posinf=3.0, neginf=-3.0)
    return torch.tensor(np.clip(x, -5, 5), device=DEV)


def _adj(G, n):
    A = np.zeros((n, n), np.float32)
    for u, v in G.edges(): A[u, v] = A[v, u] = 1.0
    deg = A.sum(1, keepdims=True); deg[deg == 0] = 1
    return torch.tensor(A / deg, device=DEV)


def _factorized_pick(pol, h, cands, greedy=False):
    by_first = {}
    for sw in cands:
        by_first.setdefault((sw[0], sw[1]), []).append(sw)
    firsts = list(by_first.keys())
    fe = pol._edge_emb(h, firsts)
    l1 = torch.clamp(pol.h1(fe).squeeze(-1), -20, 20)
    p1 = F.softmax(l1, dim=0)
    i1 = int(torch.argmax(p1)) if greedy else int(torch.multinomial(p1, 1))
    first = firsts[i1]
    seconds = by_first[first]
    se = pol._edge_emb(h, [(s[2], s[3]) for s in seconds])
    fe_rep = fe[i1].unsqueeze(0).expand(len(seconds), -1)
    l2 = torch.clamp(pol.h2(torch.cat([fe_rep, se], dim=-1)).squeeze(-1), -20, 20)
    p2 = F.softmax(l2, dim=0)
    i2 = int(torch.argmax(p2)) if greedy else int(torch.multinomial(p2, 1))
    lp = torch.log(p1[i1] + 1e-9) + torch.log(p2[i2] + 1e-9)
    return seconds[i2], lp


def train_dmgg(targets, band, episodes, seed, T=60, k_cand=32, lr=1e-3, gamma=0.97):
    torch.manual_seed(seed); rng = random.Random(seed)
    pol = FactorizedPolicy().to(DEV); opt = torch.optim.Adam(pol.parameters(), lr=lr)
    abl = base.Ablation("dmgg", k_pe=0, frac_bridge=0.0)
    specs = [base.make_spec(t) for t in targets]
    tvecs = [torch.tensor([t[k] for k in KEYS], dtype=torch.float32, device=DEV) for t in targets]
    for ep in range(episodes):
        ti = ep % len(specs); env = base.SwapEnv(specs[ti], forward_sweep=True)
        G, res = env.reset(1000 + seed * 100 + ti); G = G.copy(); n = G.number_of_nodes()
        logps, rewards = [], []
        phi0 = -float(np.abs(res).max())
        for _ in range(T):
            cands, _pe = base.candidates_for(G, n, abl)
            if not cands: break
            pool = cands if len(cands) <= k_cand else rng.sample(cands, k_cand)
            h = pol.embed(_feats(G, n), _adj(G, n), tvecs[ti])
            sw, lp = _factorized_pick(pol, h, pool, greedy=False)
            base.apply_swap(G, sw); res = env.residuals(G)
            phi1 = -float(np.abs(res).max())
            logps.append(lp); rewards.append(phi1 - phi0)
            phi0 = phi1
            if np.abs(res).max() <= TB.BAND_DEFS[band][0][0]: break
        if not logps: continue
        G_ret = []; acc = 0.0
        for r in reversed(rewards): acc = r + gamma * acc; G_ret.insert(0, acc)
        G_ret = torch.tensor(G_ret, device=DEV)
        G_ret = (G_ret - G_ret.mean()) / (G_ret.std(unbiased=False) + 1e-6)
        loss = -(torch.stack(logps) * G_ret).sum()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
        if ep % max(episodes // 4, 1) == 0:
            log.info(f"    [dmgg s{seed}] ep{ep} loss={loss.item():.2f}")
    return pol


def dmgg_traj(pol, spec, seed, T=60, k_cand=32):
    abl = base.Ablation("dmgg", k_pe=0, frac_bridge=0.0)
    env = base.SwapEnv(spec, forward_sweep=True); G, res = env.reset(seed); G = G.copy(); n = G.number_of_nodes()
    tvec = torch.tensor([spec.scalar_targets[k] for k in KEYS], dtype=torch.float32, device=DEV)
    traj = [res.copy()]; rng = random.Random(seed)
    pol.eval()
    with torch.no_grad():
        for _ in range(T):
            cands, _pe = base.candidates_for(G, n, abl)
            if not cands: break
            pool = cands if len(cands) <= k_cand else rng.sample(cands, k_cand)
            h = pol.embed(_feats(G, n), _adj(G, n), tvec)
            sw, _lp = _factorized_pick(pol, h, pool, greedy=True)
            base.apply_swap(G, sw); res = env.residuals(G); traj.append(res.copy())
    return traj


def _r_of(G):
    r = base.compute_metrics(G, ["assortativity"])["assortativity"]
    return 0.0 if (r is None or not np.isfinite(r)) else float(r)


def verify_single_r(episodes, seed, T=60, k_cand=32, shift=0.15):
    torch.manual_seed(seed); rng = random.Random(seed)
    pol = FactorizedPolicy().to(DEV); opt = torch.optim.Adam(pol.parameters(), lr=1e-3)
    abl = base.Ablation("dmgg", k_pe=0, frac_bridge=0.0)
    G0 = nx.watts_strogatz_graph(200, 6, 0.1, seed=seed); n = 200
    r0 = _r_of(G0); target = r0 + shift
    def cond(G):
        cr = _r_of(G); return torch.tensor([cr, target, target - cr, 0, 0], dtype=torch.float32, device=DEV)
    log.info(f"  [verify-r s{seed}] r0={r0:.3f} target={target:.3f}(+{shift})")
    for ep in range(episodes):
        G = G0.copy(); cur = abs(_r_of(G) - target); logps, rewards = [], []
        for _ in range(T):
            cands, _pe = base.candidates_for(G, n, abl)
            if not cands: break
            pool = cands if len(cands) <= k_cand else rng.sample(cands, k_cand)
            h = pol.embed(_feats(G, n), _adj(G, n), cond(G))
            sw, lp = _factorized_pick(pol, h, pool, greedy=False)
            base.apply_swap(G, sw); new = abs(_r_of(G) - target)
            logps.append(lp); rewards.append((cur - new) * 50.0); cur = new
            if cur < 0.01: break
        if not logps: continue
        Gr = []; acc = 0.0
        for r in reversed(rewards): acc = r + 0.97*acc; Gr.insert(0, acc)
        Gr = torch.tensor(Gr, device=DEV); Gr = (Gr - Gr.mean())/(Gr.std(unbiased=False)+1e-6)
        loss = -(torch.stack(logps)*Gr).sum()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt.step()
        if ep % max(episodes//4, 1) == 0: log.info(f"    ep{ep} loss={loss.item():.2f}")
    def rollout(mode):
        G = G0.copy(); best = abs(_r_of(G) - target)
        for _ in range(T):
            cands, _pe = base.candidates_for(G, n, abl)
            if not cands: break
            pool = cands if len(cands) <= k_cand else rng.sample(cands, k_cand)
            if mode == "random":
                sw = rng.choice(pool)
            elif mode == "greedy":
                bsw, bsc = pool[0], 1e9
                for c in pool:
                    a, b, cc, d = c; G.remove_edge(a, b); G.remove_edge(cc, d); G.add_edge(a, d); G.add_edge(cc, b)
                    sc = abs(_r_of(G) - target); G.remove_edge(a, d); G.remove_edge(cc, b); G.add_edge(a, b); G.add_edge(cc, d)
                    if sc < bsc: bsc, bsw = sc, c
                sw = bsw
            else:
                with torch.no_grad():
                    h = pol.embed(_feats(G, n), _adj(G, n), cond(G)); sw, _l = _factorized_pick(pol, h, pool, greedy=True)
            base.apply_swap(G, sw); best = min(best, abs(_r_of(G) - target))
        return best
    pol.eval(); pe = rollout("policy"); re = rollout("random"); ge = rollout("greedy")
    reached = pe < 0.02
    log.info(f"  [verify-r s{seed}] final |r-target|: policy={pe:.3f} random={re:.3f} greedy={ge:.3f}")
    return dict(seed=seed, r0=round(r0,3), target=round(target,3), policy_err=round(pe,3),
                random_err=round(re,3), greedy_err=round(ge,3), reached=int(reached), greedy_reached=int(ge < 0.02))


def run_seed(seed, episodes, n_train, n_eval, T, tag, bands=None):
    bands = bands or U12
    p = R / f"exp_d5_45_{tag}_seed{seed}.csv"
    if p.exists() and p.stat().st_size > 0:
        log.info(f"[skip] {p.name} exists"); return
    t0 = time.time()
    ttargets = e37.sample_targets(n_train, seed=1000 + seed)
    etargets = e37.sample_targets(n_eval, seed=7000 + seed)
    especs = [base.make_spec(t) for t in etargets]
    pol = train_dmgg(ttargets, "u0.3", episodes, seed, T=T)
    cfg = d0.D0Config(encoder="gcn", pe="none"); cfg.T = T
    dm = [dmgg_traj(pol, sp, 7000 + seed + ti, T=T) for ti, sp in enumerate(especs)]
    rn = [TB.run_traj("random", sp, cfg, 7000 + seed + ti) for ti, sp in enumerate(especs)]
    gr = [TB.run_traj("greedy", sp, cfg, 7000 + seed + ti, greedy_k=8) for ti, sp in enumerate(especs)]
    nT = len(especs); rows = []
    for bname in bands:
        b = _band(bname)
        rows.append(dict(exp="exp_d5_45", tag=tag, seed=seed, band=bname,
                         dmgg=round(100 * sum(TB.sat_traj(t, b) for t in dm) / nT, 1),
                         random=round(100 * sum(TB.sat_traj(t, b) for t in rn) / nT, 1),
                         greedy=round(100 * sum(TB.sat_traj(t, b) for t in gr) / nT, 1),
                         episodes=episodes, n_train=n_train, n_eval=n_eval, T=T))
    pd.DataFrame(rows).to_csv(p, index=False)
    log.info(f"[seed{seed}] wrote {p.name} ({time.time()-t0:.0f}s) " +
             " ".join(f"{r['band']}=dm{r['dmgg']}/rn{r['random']}/gr{r['greedy']}" for r in rows if r["band"] in ("u0.6", "u0.4", "u0.3")))


def aggregate(tag):
    fs = sorted(R.glob(f"exp_d5_45_{tag}_seed*.csv"))
    if not fs:
        log.error(f"[aggregate] no per-seed files for tag={tag}"); return
    raw = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    raw.to_csv(R / f"exp_d5_45_{tag}_raw.csv", index=False)
    g = raw.groupby("band", sort=False)[["dmgg", "random", "greedy"]]
    summ = g.mean().round(1).reset_index(); summ["n_seeds"] = g.size().values
    sd = g.std(ddof=1).round(1)
    for c in ("dmgg", "random", "greedy"):
        summ[f"{c}_sd"] = sd[c].values
    summ.to_csv(R / f"exp_d5_45_{tag}_summary.csv", index=False)
    log.info(f"[aggregate] {tag}: {len(fs)} seeds\n" + summ.to_string(index=False))
    return summ


def run(seeds, episodes, n_train, n_eval, T, tag, smoke=False):
    t0 = time.time(); train_band = "u0.3"; rows = []
    for seed in range(seeds):
        ttargets = e37.sample_targets(n_train, seed=1000 + seed)
        etargets = e37.sample_targets(n_eval, seed=7000 + seed)
        especs = [base.make_spec(t) for t in etargets]
        pol = train_dmgg(ttargets, train_band, episodes, seed, T=T)
        cfg = d0.D0Config(encoder="gcn", pe="none"); cfg.T = T
        for bname in BANDS:
            band = TB.BAND_DEFS[bname]; nT = len(especs)
            dm = sum(TB.sat_traj(dmgg_traj(pol, sp, 7000 + seed + ti, T=T), band) for ti, sp in enumerate(especs))
            rnd = sum(TB.sat_traj(TB.run_traj("random", sp, cfg, 7000 + seed + ti), band) for ti, sp in enumerate(especs))
            grd = sum(TB.sat_traj(TB.run_traj("greedy", sp, cfg, 7000 + seed + ti, greedy_k=8), band) for ti, sp in enumerate(especs))
            rows.append(dict(seed=seed, band=bname, dmgg=round(100*dm/nT, 1), random=round(100*rnd/nT, 1), greedy=round(100*grd/nT, 1)))
        log.info(f"[s{seed}] done ({time.time()-t0:.0f}s) u0.4: " +
                 " ".join(f"{r['band']}=dm{r['dmgg']}/rn{r['random']}/gr{r['greedy']}" for r in rows[-len(BANDS):] if r['band'] == 'u0.4'))
    df = pd.DataFrame(rows); df.to_csv(R/f"exp_d5_45_{tag}.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--n-train", type=int, default=11); ap.add_argument("--n-eval", type=int, default=12)
    ap.add_argument("--T", type=int, default=60); ap.add_argument("--tag", type=str, default="ec")
    ap.add_argument("--verify-r", action="store_true", help="check the policy on a single assortativity target")
    ap.add_argument("--seed", type=int, default=None, help="run one seed of the unified protocol (12 bands)")
    ap.add_argument("--full-bands", action="store_true", help="run all --seeds on the 12 bands, then aggregate")
    ap.add_argument("--aggregate", action="store_true", help="combine the per-seed CSV files")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    if a.smoke:
        (R / "exp_d5_45_smoke_seed0.csv").unlink(missing_ok=True)
        run_seed(0, 8, 2, 2, 15, "smoke", bands=["u0.6", "u0.4", "u0.3"])
        aggregate("smoke"); return
    if a.verify_r:
        rows = [verify_single_r(a.episodes, s, T=a.T) for s in range(a.seeds)]
        df = pd.DataFrame(rows); df.to_csv(R/"exp_d5_45_verifyR.csv", index=False)
        nr = int(df["reached"].sum())
        log.info(f"single-r target reached in {nr}/{len(df)} seeds (policy_err {df['policy_err'].mean():.3f}, random {df['random_err'].mean():.3f})")
        return
    if a.seed is not None:
        run_seed(a.seed, a.episodes, a.n_train, a.n_eval, a.T, a.tag); return
    if a.full_bands:
        for s in range(a.seeds):
            run_seed(s, a.episodes, a.n_train, a.n_eval, a.T, a.tag)
        aggregate(a.tag); return
    log.info(f"E-C DMGG device={DEV}: seeds={a.seeds} episodes={a.episodes}")
    run(a.seeds, a.episodes, a.n_train, a.n_eval, a.T, a.tag)


if __name__ == "__main__":
    main()
