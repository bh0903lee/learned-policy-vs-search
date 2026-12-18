import argparse, glob, logging, math, os, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
os.environ.setdefault("OMP_NUM_THREADS", "4"); os.environ.setdefault("MKL_NUM_THREADS", "4")
import numpy as np, pandas as pd, networkx as nx, torch, torch.nn as nn, torch.nn.functional as F
import exp30_ablation as base, exp37_random300_learned_vs_fixed as e37, d0_common as d0
import d4_tightband as TB, exp_d5_1_beam as B, d5_io
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("d5-26")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True); DEV = d0.DEV

SIZES = {"tiny": (2, 32), "small": (3, 64), "med": (4, 128), "large": (6, 256)}
KPE = 8


def get_band(bname):
    if bname in TB.BAND_DEFS: return TB.BAND_DEFS[bname]
    return (np.full(5, float(bname[1:]), np.float32), "worst")


class GPSLayer(nn.Module):
    def __init__(self, dim, use_attn, heads=4):
        super().__init__()
        self.lin = nn.Linear(dim, dim)
        self.use_attn = use_attn
        if use_attn:
            self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim); self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2*dim), nn.ReLU(), nn.Linear(2*dim, dim))

    def forward(self, h, An):
        local = F.relu(self.lin(An @ h))
        glob = 0.0
        if self.use_attn:
            a, _ = self.attn(h.unsqueeze(0), h.unsqueeze(0), h.unsqueeze(0))
            glob = a.squeeze(0)
        h = self.norm1(h + local + glob)
        h = self.norm2(h + self.ffn(h))
        return h


class GPSScorer(nn.Module):
    def __init__(self, in_dim, hidden, n_layers, use_attn):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.layers = nn.ModuleList([GPSLayer(hidden, use_attn) for _ in range(n_layers)])
        self.readout = nn.Sequential(nn.Linear(4*hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def embed(self, X, An):
        h = self.inp(X)
        for l in self.layers: h = l(h, An)
        return h

    def score_swaps(self, h, swaps):
        idx = torch.as_tensor(np.asarray(swaps, dtype=np.int64), device=h.device)
        e = h[idx].reshape(idx.shape[0], -1)
        return self.readout(e).squeeze(1)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def _state_feats(G, n, cfg_none, pe):
    Xb = d0.node_features(G, n, cfg_none)
    if pe == "lap":
        L = base.laplacian_pe(G, n, KPE)
        if L.shape[1] < KPE: L = np.pad(L, ((0, 0), (0, KPE-L.shape[1])))
        return np.concatenate([Xb, L.astype(np.float32)], axis=1)
    return Xb.astype(np.float32)


def collect_pairs(targets, band, n_states, k_cand, seed, rollout_len=12):
    cfg_none = d0.D0Config(encoder="gcn", pe="none")
    abl = cfg_none.cand_cfg()
    states, pairs = [], []
    rr = random.Random(1234 + seed)
    per_target = max(1, n_states // max(len(targets), 1))
    for ti, t in enumerate(targets):
        env = base.SwapEnv(base.make_spec(t), forward_sweep=True)
        G, res = env.reset(2000 + seed*100 + ti); G = G.copy(); n = G.number_of_nodes()
        mode_greedy = (ti % 2 == 1)
        for step in range(per_target):
            if len(states) >= n_states: break
            w0 = B.worst_scaled(res, band)
            cands, _ = base.candidates_for(G, n, abl)
            if not cands: break
            An = base.norm_adj(G, n)
            feats = {"none": _state_feats(G, n, cfg_none, "none"), "lap": _state_feats(G, n, cfg_none, "lap")}
            sidx = len(states); states.append((An, feats, w0))
            pool = cands if len(cands) <= k_cand else rr.sample(cands, k_cand)
            labels = []
            for sw in pool:
                a, bb, c, d = sw
                G.remove_edge(a, bb); G.remove_edge(c, d); G.add_edge(a, d); G.add_edge(c, bb)
                w1 = B.worst_scaled(env.residuals(G), band) if nx.is_connected(G) else w0
                G.remove_edge(a, d); G.remove_edge(c, bb); G.add_edge(a, bb); G.add_edge(c, d)
                lab = w0 - w1
                pairs.append((sidx, sw, float(lab))); labels.append((sw, w0 - w1))
            if not labels: break
            if mode_greedy:
                sw = max(labels, key=lambda x: x[1])[0]
            else:
                sw = rr.choice(pool)
            base.apply_swap(G, sw); res = env.residuals(G)
        if len(states) >= n_states: break
    return states, pairs


def _linear_r2(states, pairs, pe):
    Xs, ys = [], []
    for sidx, sw, lab in pairs:
        F4 = states[sidx][1][pe][list(sw)]
        Xs.append(F4.reshape(-1)); ys.append(lab)
    X = np.asarray(Xs, np.float32); y = np.asarray(ys, np.float32)
    ntr = int(0.8*len(y));
    Xtr, ytr, Xte, yte = X[:ntr], y[:ntr], X[ntr:], y[ntr:]
    Xtr = np.concatenate([Xtr, np.ones((len(Xtr), 1), np.float32)], 1)
    Xte = np.concatenate([Xte, np.ones((len(Xte), 1), np.float32)], 1)
    w, *_ = np.linalg.lstsq(Xtr, ytr, rcond=None)
    pred = Xte @ w
    ss_res = float(((yte - pred)**2).sum()); ss_tot = float(((yte - yte.mean())**2).sum()) + 1e-12
    return 1 - ss_res/ss_tot


def train_eval_cell(states, pairs, size, use_attn, pe, epochs, seed, batch_states=8):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    n_layers, hidden = SIZES[size]
    in_dim = 4 + (KPE if pe == "lap" else 0)
    n_states = len(states); perm = rng.permutation(n_states); ntr = int(0.8*n_states)
    tr_states, te_states = set(perm[:ntr].tolist()), set(perm[ntr:].tolist())
    tr = [p for p in pairs if p[0] in tr_states]; te = [p for p in pairs if p[0] in te_states]
    if not tr or not te: return dict(r2=float("nan"), n_params=0, n_train=len(tr), n_test=len(te))
    An_t = [states[i][0].to(DEV) for i in range(n_states)]
    X_t = [torch.tensor(states[i][1][pe], device=DEV) for i in range(n_states)]
    by_state = {}
    for sidx, sw, lab in tr: by_state.setdefault(sidx, []).append((sw, lab))
    tr_sidx = list(by_state.keys())
    net = GPSScorer(in_dim, hidden, n_layers, use_attn).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-5)
    t0 = time.time()
    for ep in range(epochs):
        rng.shuffle(tr_sidx)
        for k in range(0, len(tr_sidx), batch_states):
            batch = tr_sidx[k:k+batch_states]
            opt.zero_grad(); loss = 0.0; m = 0
            for si in batch:
                h = net.embed(X_t[si], An_t[si])
                sws = [x[0] for x in by_state[si]]; labs = torch.tensor([x[1] for x in by_state[si]], device=DEV)
                pred = net.score_swaps(h, sws)
                loss = loss + F.mse_loss(pred, labs, reduction="sum"); m += len(labs)
            (loss/max(m, 1)).backward(); opt.step()
        if ep % max(epochs//4, 1) == 0:
            log.info(f"      [{size}|attn={int(use_attn)}|pe={pe}] ep{ep} ({time.time()-t0:.0f}s)")
    net.eval(); preds, ys = [], []
    te_by = {}
    for sidx, sw, lab in te: te_by.setdefault(sidx, []).append((sw, lab))
    with torch.no_grad():
        for si, lst in te_by.items():
            h = net.embed(X_t[si], An_t[si])
            p = net.score_swaps(h, [x[0] for x in lst]).cpu().numpy()
            preds.extend(p.tolist()); ys.extend([x[1] for x in lst])
    y = np.asarray(ys, np.float32); pred = np.asarray(preds, np.float32)
    ss_res = float(((y-pred)**2).sum()); ss_tot = float(((y-y.mean())**2).sum()) + 1e-12
    return dict(r2=1-ss_res/ss_tot, n_params=net.n_params(), n_train=len(tr), n_test=len(te))


def run(seed, targets, n_states, k_cand, band_name, sizes, datas, attn_opts, pe_opts, epochs, tag):
    band = get_band(band_name)
    ttargets = e37.sample_targets(targets, seed=1000+seed)
    d5_io.save_manifest("exp_d5_26", tag, dict(seed=seed, band=band_name, targets=targets, n_states=n_states,
                        k_cand=k_cand, sizes=sizes, datas=datas, attn=attn_opts, pe=pe_opts, epochs=epochs))
    log.info(f"[seed{seed}] collecting states…(targets={targets} n_states={n_states} k_cand={k_cand} band={band_name})")
    t0 = time.time()
    states, pairs = collect_pairs(ttargets, band, n_states, k_cand, seed)
    log.info(f"[seed{seed}] collected {len(states)} states, {len(pairs)} (state,swap) pairs ({time.time()-t0:.0f}s)")
    lin = _linear_r2(states, pairs, "none")
    log.info(f"[seed{seed}] linear R²={lin:.4f}")
    rows = []
    for pe in pe_opts:
        for use_attn in attn_opts:
            for size in sizes:
                for nd in datas:
                    sub = pairs if nd >= len(pairs) else [pairs[i] for i in
                          np.random.default_rng(seed).choice(len(pairs), nd, replace=False)]
                    r = train_eval_cell(states, sub, size, bool(use_attn), pe, epochs, seed)
                    row = dict(exp="exp_d5_26", tag=tag, seed=seed, band=band_name, pe=pe,
                               attn=int(use_attn), size=size, n_layers=SIZES[size][0], hidden=SIZES[size][1],
                               n_params=r["n_params"], data=nd, n_pairs_used=min(nd, len(pairs)),
                               r2=round(r["r2"], 4), linear_r2=round(lin, 4))
                    rows.append(row)
                    log.info(f"    size={size:5s} attn={use_attn} pe={pe:4s} data={nd:>7} "
                             f"params={r['n_params']:>8} → R²={r['r2']:+.4f}")
                    pd.DataFrame(rows).to_csv(R/f"exp_d5_26_{tag+'_' if tag else ''}seed{seed}.csv", index=False)
    log.info(f"[seed{seed}] done ({time.time()-t0:.0f}s). rows={len(rows)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--targets", type=int, default=24); ap.add_argument("--n-states", type=int, default=1200)
    ap.add_argument("--k-cand", type=int, default=12); ap.add_argument("--band", type=str, default="u0.4")
    ap.add_argument("--sizes", type=str, default="tiny,small,med,large")
    ap.add_argument("--data", type=str, default="1000,3000,10000,30000")
    ap.add_argument("--attn", type=str, default="0,1"); ap.add_argument("--pe", type=str, default="none,lap")
    ap.add_argument("--epochs", type=int, default=1200); ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        log.info(f"SMOKE device={DEV}")
        run(0, targets=3, n_states=60, k_cand=6, band_name="u0.4", sizes=["tiny", "small"],
            datas=[120, 300], attn_opts=[0, 1], pe_opts=["none", "lap"], epochs=8, tag="smoke")
        return
    sizes = a.sizes.split(","); datas = [int(x) for x in a.data.split(",")]
    attn_opts = [int(x) for x in a.attn.split(",")]; pe_opts = a.pe.split(",")
    log.info(f"device={DEV} sizes={sizes} data={datas} attn={attn_opts} pe={pe_opts}")
    run(a.seed, a.targets, a.n_states, a.k_cand, a.band, sizes, datas, attn_opts, pe_opts, a.epochs, a.tag)


if __name__ == "__main__":
    main()
