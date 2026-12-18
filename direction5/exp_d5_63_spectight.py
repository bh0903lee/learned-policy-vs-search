import argparse, glob, logging, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).parent.parent/"direction4"))
sys.path.insert(0, str(Path(__file__).parent.parent/"direction0")); sys.path.insert(0, str(Path(__file__).parent.parent/"poc"))
sys.path.insert(0, str(Path(__file__).parent.parent/"src"))
import numpy as np, pandas as pd
import exp_d5_38_toltune as T34
import exp_d5_13_unified_benchmark as UNI
import d5_io
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s", datefmt="%H:%M:%S")
logging.getLogger("chdgn").setLevel(logging.WARNING); log = logging.getLogger("d5-63")
R = Path(__file__).parent/"results"; R.mkdir(exist_ok=True)
TAG = "t34_10s"
METHODS = ["random", "greedy", "value_fiedler"]
KNOBS = dict(train_targets=11, eval_targets=12, episodes=200, greedy_k=8, T=60)


def run_seed(seed, tag=TAG, knobs=KNOBS, methods=METHODS):
    T34.run_seed(seed, ["spec_tight"], methods, knobs["train_targets"], knobs["eval_targets"],
                 knobs["episodes"], knobs["greedy_k"], knobs["T"], tag)


def _paired_stats(niche, band):
    from scipy import stats as st
    v = niche[band].dropna()
    if len(v) < 2 or v.std(ddof=1) == 0:
        return dict(n=len(v), mean=float(v.mean()) if len(v) else np.nan, se=0.0, p_t=1.0, p_w=1.0)
    t = st.ttest_1samp(v, 0.0)
    try:
        w = st.wilcoxon(v).pvalue
    except Exception:
        w = np.nan
    return dict(n=len(v), mean=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(len(v))),
                p_t=float(t.pvalue), p_w=float(w))


def aggregate(tag=TAG):
    fs = sorted(glob.glob(str(R / f"{d5_io.run_id('exp_d5_38', tag)}_seed*.csv")))
    if not fs:
        print(f"[aggregate] no seed files for tag={tag}"); return
    T34.aggregate_seeds(tag)
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    sub = df[df["profile"] == "spec_tight"]
    pv = sub[sub.method == "value_fiedler"].set_index("seed")[UNI.BANDS]
    pr = sub[sub.method == "random"].set_index("seed")[UNI.BANDS]
    common = sorted(pv.index.intersection(pr.index))
    niche = pv.loc[common] - pr.loc[common]
    ns = len(common)
    rows = {b: _paired_stats(niche, b) for b in UNI.BANDS}
    s4 = rows.get("u0.4", {})
    print(f"[aggregate] {tag}: {ns} paired seeds; u0.4={s4}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--seeds", type=str, default="10-19", help="e.g. 10-19 or 10,11,12")
    ap.add_argument("--tag", type=str, default=TAG)
    ap.add_argument("--aggregate", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.aggregate:
        aggregate(a.tag); return
    if a.smoke:
        for s in (0, 1):
            (R / f"{d5_io.run_id('exp_d5_38', 'smoke_x4')}_seed{s}.csv").unlink(missing_ok=True)
            T34.run_seed(s, ["spec_tight"], ["random", "value_fiedler"], 3, 3, 10, 4, 12, "smoke_x4")
        rows = aggregate("smoke_x4")
        assert rows is not None and np.isfinite(rows["u0.4"]["mean"])
        log.info("SMOKE OK"); return
    if a.seed is not None:
        run_seed(a.seed, a.tag); return
    seeds = (list(range(int(a.seeds.split("-")[0]), int(a.seeds.split("-")[1]) + 1))
             if "-" in a.seeds else [int(s) for s in a.seeds.split(",")])
    for s in seeds:
        run_seed(s, a.tag)


if __name__ == "__main__":
    main()
