import argparse, logging, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd
import exp30_ablation as base, d0_common as d0
import exp37_random300_learned_vs_fixed as e37
import d4_tightband as TB
import exp_d5_13_unified_benchmark as UNI
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-42")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)


def _steps_to_sat(traj, band):
    for i, r in enumerate(traj):
        if TB.sat_band(r, band): return i
    return len(traj) - 1


def _greedy_point(especs, band, greedy_k, T, seed):
    cfg = d0.D0Config(encoder="gcn", pe="none"); cfg.T = T
    sat = 0; orc = []
    for ti, sp in enumerate(especs):
        traj = TB.run_traj("greedy", sp, cfg, 7000 + seed + ti, greedy_k=greedy_k)
        s = TB.sat_traj(traj, band); sat += int(s)
        orc.append(greedy_k * _steps_to_sat(traj, band))
    return float(np.mean(orc)), round(100 * sat / len(especs), 1)


def _random_point(especs, band, T, seed):
    cfg = d0.D0Config(encoder="gcn", pe="none"); cfg.T = T
    sat = sum(TB.sat_traj(TB.run_traj("random", sp, cfg, 7000 + seed + ti), band) for ti, sp in enumerate(especs))
    return 0.0, round(100 * sat / len(especs), 1)


def _value_point(especs, ttargets, band_name, value_k, T, seed):
    holder = [None]
    roller = UNI.build_roller("value_fiedler", holder, ttargets, seed, 200, 8, T)
    band = TB.BAND_DEFS[band_name]; sat = 0; orc = []
    for ti, sp in enumerate(especs):
        traj = roller(sp, 7000 + seed + ti)
        sat += int(TB.sat_traj(traj, band)); orc.append(value_k * _steps_to_sat(traj, band))
    return float(np.mean(orc)), round(100 * sat / len(especs), 1)


def run(n_eval, seeds, band_name, greedy_ks, value_ks, T, tag, smoke=False):
    t0 = time.time(); band = TB.BAND_DEFS[band_name]; rows = []
    for seed in range(seeds):
        etargets = e37.sample_targets(n_eval, seed=7000 + seed)
        ttargets = e37.sample_targets(max(8, n_eval), seed=1000 + seed)
        especs = [base.make_spec(t) for t in etargets]
        o, s = _random_point(especs, band, T, seed); rows.append(dict(seed=seed, method="random", knob=0, oracle=o, sat=s))
        log.info(f"[s{seed}] random oracle={o:.0f} sat={s} ({time.time()-t0:.0f}s)")
        for gk in greedy_ks:
            o, s = _greedy_point(especs, band, gk, T, seed)
            rows.append(dict(seed=seed, method="greedy", knob=gk, oracle=o, sat=s))
            log.info(f"[s{seed}] greedy_k={gk} oracle={o:.0f} sat={s} ({time.time()-t0:.0f}s)")
        for vk in value_ks:
            o, s = _value_point(especs, ttargets, band_name, vk, T, seed)
            rows.append(dict(seed=seed, method="value_fiedler", knob=vk, oracle=o, sat=s))
            log.info(f"[s{seed}] value_k={vk} oracle={o:.0f} sat={s} ({time.time()-t0:.0f}s)")
    df = pd.DataFrame(rows); df.to_csv(R / f"exp_d5_42_{tag}.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-eval", type=int, default=12); ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--band", type=str, default="u0.4")
    ap.add_argument("--greedy-ks", type=str, default="2,4,8,16,32"); ap.add_argument("--value-ks", type=str, default="8")
    ap.add_argument("--T", type=int, default=60); ap.add_argument("--tag", type=str, default="r4")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    gks = [int(x) for x in a.greedy_ks.split(",") if x]; vks = [int(x) for x in a.value_ks.split(",") if x]
    if a.smoke:
        log.info("SMOKE: n_eval=3, seeds=1, band=u0.6, greedy_ks=2,8, value_ks=8, T=15")
        run(3, 1, "u0.6", [2, 8], [8], 15, "smoke", smoke=True); return
    log.info(f"R4 pareto: n_eval={a.n_eval} seeds={a.seeds} band={a.band} greedy_ks={gks} value_ks={vks}")
    run(a.n_eval, a.seeds, a.band, gks, vks, a.T, a.tag)


if __name__ == "__main__":
    main()
