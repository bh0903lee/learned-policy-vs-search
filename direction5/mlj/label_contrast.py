"""
mlj/label_contrast.py — S0-4 / audit C2 + proposal 3: clip / relative / constant / residual-only contrast on the SAME
value-collection data (plan §3 S0-4).

Data: VAL.collect with the unified settings (band u0.3, depth=3, b=4, k_expand=6, rollouts=2, rollout_len=10, value_k=6)
on the banked train targets of --seed (G0 injected via bank_patched_swapenv; installed oracle for every label).
Saved once and reused (results/mlj_c2_<tag>_seed<S>_data.pkl.gz). Label tv = beam-reachable worst-scaled residual
at u0.3 (band-scaled, as in exp_d5_4).
Heads (all trained by the same single-sample Adam loop as VAL.train_value, epochs = max(4*episodes, 400), seed-fixed):
  abs_clip       graph ValueNet, label min(tv, 3.0)  (= current Paper A; smoke asserts weight equality with VAL.train_value)
                 score = V(G', r')
  abs_noclip     graph ValueNet, label tv                                   score = V
  rel            graph ValueNet, label min(tv / max(W_state/u, 1e-3), 1)    score = V * W'   (Paper B exp_pc1 :1006, :807-813)
  rel_const      no model, V == 1                                           score = W'       (= greedy-W)
  res_only_rel   MLP(5 -> 64 -> 1) on the residual only, relative label     score = V * W'   (Paper B ResOnlyNet)
  res_only_clip  MLP on the residual only, clipped absolute label           score = V
  greedy_wl1     reference scorer (no model)                                score = weighted L1 (W_POT)
W' = max|r'| of the candidate (u-free; ranking-equivalent to the band-scaled W for uniform bands); W_state = max|res|.
Reported: label saturation (tv >= 3.0; relative label == 1.0), prediction variance (within state across candidates,
and global), candidate rank agreement (Spearman) with true one-step W' and with greedy-wl1, top-1 agreement, one-step
W' regret on held-out eval states (G0 + seeded random-walk states of the eval targets, up to --rank-cands valid
candidates each), and rollout satisfaction on all 12 bands (protocol.rollout, method='head', --conn/--K/--T).
Outputs (results/): mlj_c2_<tag>_seed<S>_{data.pkl.gz, labels.csv, state.csv (state/candidate graph hashes, swap,
5 residuals, every head's V and score), heads.csv, traj.csv (per head x target x step: swap, graph hash, residuals),
rollout_targets.csv, rollout.csv, summary.md, bundle.json}; checkpoints/mlj_c2_<tag>_seed<S>_<head>.pt.
Completion = a COMPLETE bundle (kind mlj_c2, all required files with sha256, same fingerprint), never a single file.
Caches/checkpoints carry fingerprints (collection config + code + ORACLE_ID + train-bank digests); a mismatch is
refused. --force-eval recomputes evaluation only; --retrain retrains heads; --recollect re-runs the collection.
Usage (from direction5/):
  python mlj/label_contrast.py --seed 0 --tag r_mlj_c2
  python mlj/label_contrast.py --smoke
"""
from __future__ import annotations

import argparse, dataclasses, gzip, logging, pickle, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mlj import protocol as P            # noqa: E402
from mlj import oracle_stability as S02  # noqa: E402  (random_walk state generator)

import numpy as np, pandas as pd, torch, torch.nn as nn   # noqa: E402
from scipy import stats                  # noqa: E402
import networkx as nx                    # noqa: E402
import d0_common as d0                   # noqa: E402
import exp30_ablation as base            # noqa: E402
import exp_d5_4_value_policy as VAL      # noqa: E402

log = logging.getLogger("mlj.c2")
EXP = "mlj_c2"
HEADS = ["abs_clip", "abs_noclip", "rel", "rel_const", "res_only_rel", "res_only_clip", "greedy_wl1"]
TRAINED = {"abs_clip": ("graph", "clip"), "abs_noclip": ("graph", "noclip"), "rel": ("graph", "rel"),
           "res_only_rel": ("res", "rel"), "res_only_clip": ("res", "clip")}
U_TRAIN = float(P.TRAIN_BAND[1:])


class ResOnlyNet(nn.Module):
    """Residual-only head (graph ignored), same as Paper B ResOnlyNet without family features."""
    def __init__(self):
        super().__init__(); self.head = nn.Sequential(nn.Linear(5, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, res):
        return self.head(res).squeeze()


def labels_of(kind, data):
    tv = np.array([d[2] for d in data], np.float64)
    if kind == "clip":
        return np.array([min(x, 3.0) for x in tv], np.float32)
    if kind == "noclip":
        return tv.astype(np.float32)
    if kind == "rel":
        ws = np.array([float(np.abs(np.asarray(d[1], np.float32)).max()) for d in data])
        return np.array([min(t / max(w / U_TRAIN, 1e-3), 1.0) for t, w in zip(tv, ws)], np.float32)
    raise ValueError(kind)


def train_head(arch, cfg, data, tgt, epochs, seed):
    """Replica of VAL.train_value's loop with an explicit label array (and a residual-only arch)."""
    torch.manual_seed(seed)
    in_dim = 4 + (cfg.k_pe if cfg.pe != "none" else 0)
    net = (VAL.ValueNet(in_dim, cfg) if arch == "graph" else ResOnlyNet()).to(P.DEV)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr); rng = np.random.default_rng(seed)
    if not data:
        return net
    for ep in range(epochs):
        i = int(rng.integers(len(data))); G, res, _ = data[i]; n = G.number_of_nodes()
        if arch == "graph":
            X = torch.tensor(d0.node_features(G, n, cfg), device=P.DEV)
            An = d0.norm_adj_dev(G, n); Araw = d0.dense_raw_adj(G, n) if cfg.encoder in ("gin", "gat") else An
            pred = net.forward(An, Araw, X, torch.tensor(res, device=P.DEV))
        else:
            pred = net.forward(torch.tensor(res, device=P.DEV))
        loss = (pred - torch.tensor(float(tgt[i]), device=P.DEV)) ** 2
        opt.zero_grad(); loss.backward(); opt.step()
    return net


def make_score_fn(head, net, cfg):
    """score_fn(G', n, r_tol, r_prof) -> lower is better (+ returns raw V via attribute for diagnostics)."""
    def V(G, n, r):
        if head in ("rel_const", "greedy_wl1"):
            return 1.0
        if TRAINED[head][0] == "graph":
            with torch.no_grad():
                return VAL.value_of(net, G, n, r, cfg)
        with torch.no_grad():
            return float(net.forward(torch.tensor(r, device=P.DEV)))

    def f(G, n, r, rp):
        if head == "greedy_wl1":
            return P.score_res("wl1", rp)
        Wp = float(np.abs(rp).max())
        if head == "rel_const":
            return Wp
        v = V(G, n, r)
        return v * Wp if TRAINED[head][1] == "rel" else v
    f.V = V
    return f


def data_fingerprint(a, train_entries, cfg):
    return P.fingerprint(collect=dict(band=P.TRAIN_BAND, depth=a.depth, b=a.b, k_expand=a.k_expand, rollouts=a.rollouts,
                                      rollout_len=a.rollout_len, value_k=a.value_collect_k, seed=a.seed,
                                      cand_cfg=str(cfg.cand_cfg())),
                         code=P.code_version(), oracle_id=P.oracle_id(), train_bank=P.bank_digests(train_entries))


def collect_or_load(a, train_entries, cfg):
    """Reuse the saved collection ONLY if its fingerprint matches (else refuse; --recollect regenerates). Atomic write."""
    p = P.RES / f"{EXP}_{a.tag}_seed{a.seed}_data.pkl.gz"
    dfp = data_fingerprint(a, train_entries, cfg)
    blob = None if a.recollect else P.load_or_quarantine(p, P.gz_pickle_load)
    if blob is not None:
        if blob.get("fingerprint") != dfp:
            raise SystemExit(f"{p.name}: data fingerprint {str(blob.get('fingerprint'))[:12]} != {dfp[:12]} "
                             f"(collection config / code / oracle / train bank changed): new --tag or --recollect")
        if P.sha256_json(blob["data"]) != blob.get("content_id"):
            raise SystemExit(f"{p.name}: data content id mismatch (file altered): --recollect")
        data = [(P.graph_from_record(g), np.asarray(r, np.float32), float(tv)) for g, r, tv in blob["data"]]
        log.info(f"[c2] loaded {len(data)} pairs from {p.name}"); return data, blob["meta"], dfp, blob["content_id"], p
    tm = P.Timer()
    with P.bank_patched_swapenv(train_entries), P.ORACLE.phase("collect"):
        P.seed_everything(a.seed)
        data = VAL.collect(P.get_band(P.TRAIN_BAND), [e["target"] for e in train_entries], a.seed, cfg,
                           depth=a.depth, b=a.b, k_expand=a.k_expand, rollouts=a.rollouts,
                           rollout_len=a.rollout_len, value_k=a.value_collect_k)
    meta = {"pairs": len(data), **tm.read(), "train_g0_sha1": [e["g0_sha1"] for e in train_entries]}
    ser = [(P.graph_to_record(G), [float(x) for x in r], float(tv)) for G, r, tv in data]
    cid = P.sha256_json(ser)               # DATA CONTENT ID: heads/results depend on it (R2-M02)
    P.atomic_pickle_gz({"fingerprint": dfp, "content_id": cid, "oracle": P.ORACLE_MODE, "ORACLE_ID": P.oracle_id(),
                        "meta": meta, "CODE_VERSION": P.code_version(), "attempt_id": P.ATTEMPT_ID, "data": ser}, p)
    log.info(f"[c2] collected {len(data)} pairs ({meta['wall_s']}s, {meta['oracle_calls']} oracle) -> {p.name}")
    return data, meta, dfp, cid, p


def eval_states(a, eval_entries):
    """Held-out states: G0 + seeded random-walk states of each eval target (oracle-free generation)."""
    out = []
    for e in eval_entries:
        out.append((e, P.graph_from_record(e["graph"]), 0))
        for L, G in sorted(S02.random_walk(e, a.state_steps, a.seed + 77).items()):
            out.append((e, G, L))
    return out


def state_rows(a, states, fns):
    rows = []
    for si, (e, G, L) in enumerate(states):
        env = P.BankEnv(e); n = G.number_of_nodes()
        law = P.CandidateLaw("seeded", a.seed, e["target_id"], base.Ablation("c2", k_pe=6, frac_bridge=0.5))
        cands, _pe, _nb = law.pool(G, n, 20_000 + L, stream="aux")
        was = nx.is_connected(G); ncc0 = 1 if was else nx.number_connected_components(G)
        took = 0; st_h = P.edge_sha1(G)
        for i in law.order(len(cands), 20_000 + L, stream="aux"):
            if took >= a.rank_cands:
                break
            sw = cands[i]; base.apply_swap(G, sw)
            if not P._valid_after(G, was, ncc0):
                base.apply_swap(G, P._revert(sw)); continue
            r = P._try_res(env, G)
            if r is None:
                base.apply_swap(G, P._revert(sw)); continue
            d = {"state": si, "seed": e["seed"], "target_id": e["target_id"], "walk_step": L, "cand": took,
                 "state_sha1": st_h, "a": sw[0], "b": sw[1], "c": sw[2], "d": sw[3], "cand_sha1": P.edge_sha1(G),
                 **{f"r_{k}": float(r[i]) for i, k in enumerate(P.KEYS)},
                 "W1": float(np.abs(r).max()), "wl1": P.score_res("wl1", r)}
            for h, f in fns.items():
                d[f"V_{h}"] = float(f.V(G, n, r)); d[f"S_{h}"] = float(f(G, n, r, r))
            base.apply_swap(G, P._revert(sw)); took += 1
            rows.append(d)
    return pd.DataFrame(rows)


def head_metrics(st):
    out = []
    for h in HEADS:
        sp_w, sp_g, top_w, top_g, reg, vin = [], [], [], [], [], []
        for _, g in st.groupby("state"):
            if len(g) < 2:
                continue
            s = g[f"S_{h}"].values; w = g["W1"].values; gl = g["wl1"].values; v = g[f"V_{h}"].values
            sp_w.append(stats.spearmanr(s, w).statistic if np.ptp(s) > 0 else np.nan)
            sp_g.append(stats.spearmanr(s, gl).statistic if np.ptp(s) > 0 else np.nan)
            c = int(np.argmin(s)); top_w.append(int(c == int(np.argmin(w)))); top_g.append(int(c == int(np.argmin(gl))))
            reg.append(float(w[c] - w.min())); vin.append(float(np.var(v)))
        out.append({"head": h, "n_states": len(reg), "spearman_vs_W1": np.nanmean(sp_w) if sp_w else np.nan,
                    "spearman_vs_greedy_wl1": np.nanmean(sp_g) if sp_g else np.nan,
                    "top1_eq_W1": np.mean(top_w) if top_w else np.nan,
                    "top1_eq_greedy_wl1": np.mean(top_g) if top_g else np.nan,
                    "regret_W1_mean": np.mean(reg) if reg else np.nan,
                    "pred_var_within_state": np.mean(vin) if vin else np.nan,
                    "pred_var_global": float(np.var(st[f"V_{h}"].values)) if len(st) else np.nan,
                    "frac_states_constant_score": float(np.mean([np.isnan(x) for x in sp_w])) if sp_w else np.nan})
    return pd.DataFrame(out)


def run(a):
    P.set_oracle(a.oracle)
    cfg = d0.D0Config(encoder="gcn", pe=a.pe); cfg.T = a.T
    train_entries = P.load_bank(a.seed, "train", a.train_targets, a.bank_dir)
    eval_entries = P.load_bank(a.seed, "eval", a.eval_targets, a.bank_dir)
    pre = f"{EXP}_{a.tag}_seed{a.seed}"
    if a.recollect:                         # new data content -> dependent heads and results are regenerated
        a.retrain = True; a.force_eval = True
    data, cmeta, dfp, cid, data_path = collect_or_load(a, train_entries, cfg)
    epochs = max(a.episodes * 4, 400) if not a.smoke else a.smoke_epochs
    rfp = P.fingerprint(data_fp=dfp, data_content=cid, epochs=epochs, pe=a.pe,
                        eval=[a.eval_targets, a.T, a.K, a.conn, a.state_steps, a.rank_cands], code=P.code_version(),
                        oracle_id=P.oracle_id(), eval_bank=P.bank_digests(eval_entries))
    bundle = P.RES / f"{pre}_bundle.json"
    req = P.rel_names(bundle, P.required_files(EXP, P.RES / pre, data=data_path,
                                               ckpts=[P.CKPT / f"{pre}_{h}.pt" for h in TRAINED]))
    if P.completion_gate(bundle, rfp, force=(a.force_eval or a.retrain), what=pre, kind=EXP, required=req):
        return None, None
    mp = P.write_manifest(EXP, a.tag, a.seed, "c2", vars(a), fp=rfp)
    files = [data_path]
    # label stats
    tv = np.array([d[2] for d in data]); rel = labels_of("rel", data) if data else np.array([])
    lab = pd.DataFrame([{"pairs": len(data), "tv_mean": tv.mean(), "tv_median": np.median(tv), "tv_max": tv.max(),
                         "sat_frac_tv_ge_3": float((tv >= 3.0).mean()), "rel_frac_eq_1": float((rel >= 1.0).mean()),
                         "tv_le_1_frac": float((tv <= 1.0).mean()), **{f"collect_{k}": v for k, v in cmeta.items()
                                                                      if not isinstance(v, list)}}])
    P.atomic_to_csv(P.stamp(lab, rfp), P.RES / f"{pre}_labels.csv"); files.append(P.RES / f"{pre}_labels.csv")
    nets = {}
    for h, (arch, lk) in TRAINED.items():
        ck = P.CKPT / f"{pre}_{h}.pt"
        hfp = P.fingerprint(data_fp=dfp, data_content=cid, head=h, epochs=epochs, cfg=dataclasses.asdict(cfg), seed=a.seed,
                            code=P.code_version())
        blob = None if a.retrain else P.load_or_quarantine(ck, P.torch_load)
        if blob is not None and blob.get("fingerprint") != hfp:
            raise SystemExit(f"{ck.name}: head fingerprint mismatch (data/epochs/cfg/code changed): new --tag or --retrain")
        if blob is not None:
            net = (VAL.ValueNet(4 + (cfg.k_pe if cfg.pe != "none" else 0), cfg) if arch == "graph" else ResOnlyNet()).to(P.DEV)
            net.load_state_dict(blob["state_dict"])
        else:
            P.seed_everything(a.seed); tm = P.Timer()
            net = train_head(arch, cfg, data, labels_of(lk, data), epochs, a.seed)
            P.atomic_torch_save({"state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()}, "head": h,
                                 "cfg": dataclasses.asdict(cfg), "epochs": epochs, "oracle": P.ORACLE_MODE,
                                 "ORACLE_ID": P.oracle_id(), "fingerprint": hfp, "train_cost": tm.read(),
                                 "CODE_VERSION": P.code_version()}, ck)
        net.eval(); nets[h] = net
    if a.smoke:   # the replica loop must reproduce VAL.train_value exactly for the clipped label
        P.seed_everything(a.seed)
        ref = VAL.train_value(cfg, data, epochs, a.seed)
        same = all(torch.equal(x, y) for x, y in zip(ref.state_dict().values(), nets["abs_clip"].state_dict().values()))
        assert same, "train_head(clip) != VAL.train_value"
        log.info("[c2] train_head(abs_clip) == VAL.train_value: weights identical")
    fns = {h: make_score_fn(h, nets.get(h), cfg) for h in HEADS}
    # state-level ranking
    tm = P.Timer()
    st = state_rows(a, eval_states(a, eval_entries), fns)
    st["oracle"] = P.ORACLE_MODE; st["fingerprint"] = rfp
    P.atomic_to_csv(P.stamp(st, rfp), P.RES / f"{pre}_state.csv"); files.append(P.RES / f"{pre}_state.csv")
    hm = head_metrics(st); hm["oracle"] = P.ORACLE_MODE; hm["CODE_VERSION"] = P.code_version()
    P.atomic_to_csv(P.stamp(hm, rfp), P.RES / f"{pre}_heads.csv"); files.append(P.RES / f"{pre}_heads.csv")
    log.info(f"[c2] state ranking: {len(st)} candidates ({tm.read()})")
    # rollouts
    tr, sat, trows = [], [], []
    for h in HEADS:
        rc = P.RolloutCfg("head", T=a.T, K=a.K, conn=a.conn, rng=("legacy" if a.conn == "legacy" else "seeded"),
                          seed=a.seed, legacy_flavor="value", record_traj=True)
        summs = []
        for e in eval_entries:
            rows, s = P.rollout(e, rc, score_fn=fns[h])
            trows += [{"head": h, "seed": a.seed, **r} for r in rows]       # M10: keep per-step rows
            summs.append({"head": h, **s})
        tr += summs
        sat += P.band_rows_from_summaries(summs, {"head": h, "seed": a.seed, "conn": a.conn, "K": a.K, "T": a.T,
                                                  "oracle": P.ORACLE_MODE, "ORACLE_ID": P.oracle_id(),
                                                  "CODE_VERSION": P.code_version(), "fingerprint": rfp})
        log.info(f"[c2] rollout {h}: u0.3={sat[-5]['sat_rate']} u0.4={sat[-6]['sat_rate']}")
    for nm, df in (("traj", pd.DataFrame(trows)), ("rollout_targets", pd.DataFrame(tr))):
        P.atomic_to_csv(P.stamp(df, rfp), P.RES / f"{pre}_{nm}.csv"); files.append(P.RES / f"{pre}_{nm}.csv")
    sat = P.stamp(pd.DataFrame(sat), rfp); P.atomic_to_csv(sat, P.RES / f"{pre}_rollout.csv")
    files.append(P.RES / f"{pre}_rollout.csv")
    piv = sat.pivot(index="band", columns="head", values="sat_rate").reindex(P.BANDS)
    md = [f"# S0-4 label contrast ({a.tag}, seed {a.seed})", "",
          f"- oracle {P.ORACLE_MODE}; pe={a.pe}; epochs={epochs}; collect depth={a.depth} b={a.b} k_expand={a.k_expand} "
          f"rollouts={a.rollouts} len={a.rollout_len} value_k={a.value_collect_k}; eval targets={a.eval_targets}, "
          f"T={a.T}, K={a.K}, conn={a.conn}; CODE_VERSION {P.code_version()}", "", "## labels", lab.to_markdown(index=False),
          "", "## heads (held-out states)", hm.to_markdown(index=False), "", "## rollout sat % (band x head)",
          piv.to_markdown()]
    md.insert(1, f"- fingerprint {rfp} · attempt {P.ATTEMPT_ID} · data content id {cid}")
    P.atomic_write_text(P.RES / f"{pre}_summary.md", "\n".join(md) + "\n"); files.append(P.RES / f"{pre}_summary.md")
    files += [P.CKPT / f"{pre}_{h}.pt" for h in TRAINED]
    P.write_bundle(bundle, rfp, files, {"data_content_id": cid}, kind=EXP, manifest=mp)   # LAST = done marker
    return hm, sat


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=None); ap.add_argument("--tag", type=str, default="r_mlj_c2")
    ap.add_argument("--oracle", type=str, default="dense", choices=P.ORACLE_CHOICES)
    ap.add_argument("--pe", type=str, default="fiedler", choices=["fiedler", "none"])
    ap.add_argument("--train-targets", type=int, default=12); ap.add_argument("--eval-targets", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--depth", type=int, default=3); ap.add_argument("--b", type=int, default=4)
    ap.add_argument("--k-expand", type=int, default=6); ap.add_argument("--rollouts", type=int, default=2)
    ap.add_argument("--rollout-len", type=int, default=10); ap.add_argument("--value-collect-k", type=int, default=6)
    ap.add_argument("--state-steps", type=int, nargs="+", default=[5, 10, 15])
    ap.add_argument("--rank-cands", type=int, default=16)
    ap.add_argument("--T", type=int, default=60); ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--conn", type=str, default="reject", choices=["reject", "legacy"])
    ap.add_argument("--bank-dir", type=str, default=None)
    ap.add_argument("--force-eval", action="store_true", help="recompute evaluation outputs (reuse matching data/heads)")
    ap.add_argument("--force", dest="force_eval", action="store_true", help="deprecated alias of --force-eval")
    ap.add_argument("--retrain", action="store_true", help="retrain the heads (atomically replace checkpoints)")
    ap.add_argument("--recollect", action="store_true", help="re-run the value collection (replace the data cache)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.smoke_epochs = 30
    if a.smoke:
        a.seed, a.tag, a.train_targets, a.eval_targets = 9000, "r_mlj_smoke_c2", 2, 2
        a.depth, a.b, a.k_expand, a.rollout_len, a.state_steps, a.rank_cands, a.T, a.K = 1, 2, 3, 2, [3], 4, 3, 3
        a.bank_dir = a.bank_dir or str(P.RES / "g0bank_r_mlj_smoke")
    if a.seed is None:
        ap.error("--seed is required")
    P.check_tag(a.tag, smoke=a.smoke)
    if a.oracle != "dense":
        a.tag = f"{a.tag}_or{a.oracle}"
    P.setup_logging(P.LOGS / f"{EXP}_{a.tag}_seed{a.seed}.log")
    hm, sat = run(a)
    if hm is None:
        return
    if a.smoke:
        assert set(hm["head"]) == set(HEADS) and set(sat["band"]) == set(P.BANDS)
        assert run(a)[0] is None, "identical rerun must skip"
        a.retrain = True
        assert run(a)[0] is not None, "R2-M02: --retrain must not be skipped"
        a.retrain = False; a.recollect = True
        assert run(a)[0] is not None, "R2-M02: --recollect must regenerate"
        a.recollect = False; a.force_eval = False; a.retrain = False
        assert run(a)[0] is None and P.bundle_status(P.RES / f"{EXP}_{a.tag}_seed{a.seed}_bundle.json")[0] == "complete"
        log.info("SMOKE OK (skip / retrain / recollect / bundle verified)")


if __name__ == "__main__":
    main()
