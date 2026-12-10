"""
exp_d5_48_figs.py — exp_d5_48(워밍스타트/차수열 confound 통제) 그림 2장 재생성.

배경: 두 그림이 2026-08-03 세션의 임시코드로 만들어져 재현 스크립트가 없었음(뼈대 §P4 잔여과제).
본 스크립트가 raw CSV → PNG를 결정론적으로 재생성한다. 동시에 원본의 두 결함을 고침:
  (i) y축 라벨이 잘림($u=0.4$가 캔버스 밖) → constrained_layout + figsize 확보,
  (ii) greedy−random과 (b) 막대에 오차막대 부재 → seed SE 표기(니치만 있던 비대칭 해소).

스타일=exp_d5_44_pubfigs.py 준수(title 없음·npg 팔레트·4 spine·그리드 없음·dpi300·fonttype42).
입력: results/exp_d5_48_wsA_raw.csv (a) · results/exp_d5_48_wsB_raw.csv (b)
출력: results/fig_warmstart_sigma.png · results/fig_warmstart_realdeg.png
"""
import numpy as np, pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = Path(__file__).parent / "results"
BAND = "u0.4"
C_GREEDY, C_VALUE, C_RBIND, C_WS = "#3C5488", "#E64B35", "#00A087", "#8C8C8C"

plt.rcParams.update({
    "font.size": 17, "axes.labelsize": 17, "xtick.labelsize": 15, "ytick.labelsize": 15,
    "legend.fontsize": 15, "axes.linewidth": 1.1, "lines.linewidth": 2.2, "lines.markersize": 6.5,
    "font.family": "DejaVu Sans", "pdf.fonttype": 42,
})


def _paired(raw, index_cols):
    """(index, seed) 단위 method 피벗 + seed별 paired 차이. sat_rate는 타깃 평균."""
    piv = raw[raw.band == BAND].pivot_table(index=index_cols + ["seed"], columns="method",
                                            values="sat_rate")
    piv["niche"] = piv["value_fiedler"] - piv["random"]
    piv["gap"] = piv["greedy"] - piv["random"]
    return piv


def fig_a():
    raw = pd.read_csv(RES / "exp_d5_48_wsA_raw.csv")
    raw = raw[raw["mode"] == "a"]
    piv = _paired(raw, ["family"]).join(
        raw.groupby(["family", "seed"])[["sigma_e2", "r_binding"]].first())
    g = piv.groupby("family")
    tab = pd.DataFrame({
        "sigma_e2": g.sigma_e2.mean(), "r_binding": g.r_binding.mean(),
        "gap": g.gap.mean(), "gap_se": g.gap.sem(),
        "niche": g.niche.mean(), "niche_se": g.niche.sem(),
    }).sort_values("sigma_e2")

    fig, ax = plt.subplots(figsize=(6.0, 5.8), constrained_layout=True)
    x = tab.sigma_e2.values
    ax.errorbar(x, tab.gap, yerr=tab.gap_se, color=C_GREEDY, marker="o", capsize=3,
                label="greedy $-$ random")
    ax.errorbar(x, tab.niche, yerr=tab.niche_se, color=C_VALUE, marker="D", capsize=3,
                label="value $-$ random (niche)")
    ax.axhline(0, color="0.6", ls="--", lw=1.2, zorder=0)
    ax.set_xscale("log")
    ax.set_xlabel(r"degree heterogeneity  $\sigma_e^2$  (log)")
    ax.set_ylabel(f"satisfaction gap (pp),  $u={BAND[1:]}$")
    ax.tick_params(width=1.1, length=5)

    ax2 = ax.twinx()
    ax2.plot(x, tab.r_binding, color=C_RBIND, ls=":", marker="s", label=r"$r$-binding %")
    ax2.set_ylabel(r"$r$-binding fraction (%)", color=C_RBIND)
    ax2.tick_params(axis="y", colors=C_RBIND, width=1.1, length=5)
    ax2.set_ylim(0, max(70, tab.r_binding.max() * 1.15))

    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    # ★legend를 축 아래 외부로(데이터 침범 원천 차단, (b)와 균형) — 2026-08-06 사용자 지시
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
              frameon=False, columnspacing=1.2, handlelength=1.6)

    p = RES / "fig_warmstart_sigma.png"
    fig.savefig(p, dpi=300); plt.close(fig)
    print(f"wrote {p}\n{tab.round(1).to_string()}")


def fig_b():
    raw = pd.read_csv(RES / "exp_d5_48_wsB_raw.csv")
    raw = raw[raw["mode"] == "b"]
    sub = raw[(raw.band == BAND) & (raw.method == "greedy")]
    per_seed = sub.groupby(["label", "warm", "seed"])["sat_rate"].mean().reset_index()
    NICE_NAMES = {"adjnoun":"word adjacency","as_19990829":"AS (1999)","celegans_metabolic":"C. elegans metabolic",
        "celegans_neural":"C. elegans neural","copenhagen_calls":"Copenhagen calls","copenhagen_sms":"Copenhagen sms",
        "dolphins":"dolphins","football":"football","jazz":"jazz","netscience":"netscience","polbooks":"political books"}   # 표 L.1과 동일 명칭(2026-08-28)
    per_seed["label"] = per_seed["label"].map(lambda s: NICE_NAMES.get(s, s))
    m = per_seed.pivot_table(index="label", columns="warm", values="sat_rate", aggfunc="mean")
    se = per_seed.pivot_table(index="label", columns="warm", values="sat_rate", aggfunc="sem")
    order = m.sort_values("own", ascending=False).index          # 구제된 망이 왼쪽
    m, se = m.loc[order], se.loc[order]

    # ★가로 막대로 전환(세로막대 11개 가로배열 → 폰트 과소; 2026-08-06 사용자 지시)
    fig, ax = plt.subplots(figsize=(6.0, 5.8), constrained_layout=True)
    yi = np.arange(len(order))[::-1]; w = 0.38                     # 구제된 망이 위쪽
    ax.barh(yi + w / 2, m["own"], w, xerr=se["own"], capsize=3, color=C_VALUE,
            label="own-degree warm start")
    ax.barh(yi - w / 2, m["ws"], w, xerr=se["ws"], capsize=3, color=C_WS,
            label="WS warm start (benchmark)")
    ax.set_yticks(yi); ax.set_yticklabels(order)
    ax.set_xlabel(f"greedy satisfaction at $u={BAND[1:]}$ (%)", fontsize=14)
    ax.set_xlim(0, 108)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=1, frameon=False)
    ax.tick_params(width=1.1, length=5)

    p = RES / "fig_warmstart_realdeg.png"
    fig.savefig(p, dpi=300); plt.close(fig)
    print(f"wrote {p}\n{m.round(1).to_string()}")


if __name__ == "__main__":
    fig_a()
    fig_b()
