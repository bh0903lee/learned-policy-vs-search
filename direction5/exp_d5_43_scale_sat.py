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
E26.SIZES.update({"xlarge": (8, 384), "xxlarge": (10, 512), "xxxlarge": (12, 640)})


def _train_net(states, pairs, size, use_attn, pe, epochs, seed, batch_states=8):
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
    states, pairs = E26.collect_pairs(ttargets, band, n_states, k_cand, seed)
    log.info(f"  states={len(states)} pairs={len(pairs)} ({time.time()-t0:.0f}s)")
    etargets = e37.sample_targets(n_eval, seed=7000+seed); especs = [base.make_spec(t) for t in etargets]
    cfg = d0.D0Config(encoder="gcn", pe="none"); cfg.T = T
    rnd = round(100*sum(TB.sat_traj(TB.run_traj("random", sp, cfg, 7000+seed+ti), band) for ti, sp in enumerate(especs))/n_eval, 1)
    grd = round(100*sum(TB.sat_traj(TB.run_traj("greedy", sp, cfg, 7000+seed+ti, greedy_k=k_cand), band) for ti, sp in enumerate(especs))/n_eval, 1)
    log.info(f"baselines @{band_name}: random={rnd} greedy(k{k_cand})={grd}")
    rows = []
    for size in sizes:
        net, r2, npar = _train_net(states, pairs, size, use_attn, pe, epochs, seed)
        if net is None: continue
        psat = _policy_sat(net, especs, band, pe, T, k_cand, seed)
        rows.append(dict(size=size, n_params=npar, r2=round(r2, 3), policy_sat=psat, random_sat=rnd, greedy_sat=grd))
        log.info(f"[{size} {npar//1000}k] R²={r2:.3f}  policy_sat={psat}  (rand {rnd}·greedy {grd}) ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows); df.to_csv(R/f"exp_d5_43_{tag}.csv", index=False)
    return df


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
