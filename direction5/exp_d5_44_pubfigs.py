"""
exp_d5_44_pubfigs.py — 논문급(publication) figure 재생성 (ICLR/Nature 스타일).

요구(사용자, 2026-07-18 개정):
 - title 없음(설명=md 캡션). Nature npg 색 팔레트 통일. ★박스(4 spine) 유지. 그리드 없음.
 - 숫자축 실제값 간격(band 비균일, loose좌→tight우). ★x눈금 촘촘. 큰 폰트. legend 데이터 침범 금지.
 - ★비슷한 유형 figure는 비율 통일(band-line plots = 동일 figsize). 겹침=시각 위계. SE=fill_between.
 - 고해상도 dpi300 + pdf.fonttype42. md엔 <img width>로 작게.
 - Figure2(전체 method): ★각 방법 개별 표시 + error 영역. Figure4: ★N100∼2000·⟨k⟩·u 포함 2패널 재설계.
재사용: results/exp_d5_13_uni_seed*.csv, exp_d5_18_scale_summary.csv, exp_d5_19_{p0plus,largeN}_summary.csv.
"""
import glob
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
RES = Path(__file__).parent / "results"

COL = {"greedy": "#3C5488", "beam": "#00A087", "random": "#8C8C8C", "value_fiedler": "#E64B35",
       "value_none": "#F39B7F", "bc": "#4DBBD5", "dagger": "#91D1C2", "scst": "#7E6148",
       "ppo": "#B09C85", "reinforce": "#DC9E00"}
MRK = {"greedy": "o", "beam": "s", "random": "^", "value_fiedler": "D", "value_none": "v",
       "bc": "P", "dagger": "X", "scst": "*", "ppo": "h", "reinforce": "d"}
BANDS = ["u1.0", "u0.8", "u0.6", "u0.5", "u0.45", "u0.4", "u0.35", "u0.3", "u0.25", "u0.2", "u0.15", "u0.1"]
BV = {b: float(b[1:]) for b in BANDS}
XT = [1.0, 0.8, 0.6, 0.4, 0.2, 0.1]                          # 촘촘하되 겹침 방지(비균일축 우측 여유)
LINE_FS = (5.0, 5.2)                                        # ★박스가 가로로 길지 않게(legend 제외 시 ≈정사각)

# ★폰트 비율 통일: 축이름(label) 15 · 축레이블(tick) 13 · legend 14 (축이름 축소로 잘림 방지, legend 상향)
plt.rcParams.update({
    "font.size": 15, "axes.labelsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
    "legend.fontsize": 14, "axes.linewidth": 1.1, "lines.linewidth": 2.2, "lines.markersize": 6.5,
    "font.family": "DejaVu Sans", "pdf.fonttype": 42,
})


def _load_uni():
    d = pd.concat([pd.read_csv(f) for f in glob.glob(str(RES / "exp_d5_13_uni_seed*.csv"))], ignore_index=True)
    return d.groupby(["method", "band"])["sat_rate"].agg(["mean", "sem"]).reset_index()


def _band_axes(ax, ylab):
    ax.grid(False)                                           # 그리드 없음, ★박스(4 spine)는 유지
    ax.set_xlim(1.03, 0.07); ax.set_xticks(XT)
    ax.set_xlabel("band tolerance $u$  (loose → tight)"); ax.set_ylabel(ylab)
    ax.tick_params(width=1.1, length=5)


def _series(g, m):
    sub = g[g["method"] == m].set_index("band").reindex(BANDS)
    return np.array([BV[b] for b in BANDS]), sub["mean"].values, sub["sem"].values


def _legend_balanced(ax, ncol=3, **kw):
    """★열당 항목을 균등 분배(예: 7항목/3열 = 3,2,2). matplotlib은 col-major 3,3,1이라 blank 패딩으로 교정."""
    from matplotlib.lines import Line2D
    h, l = ax.get_legend_handles_labels()
    n = len(h); base, rem = divmod(n, ncol)
    sizes = [base + (1 if c < rem else 0) for c in range(ncol)]   # [3,2,2] for n=7
    maxr = max(sizes) if sizes else 0
    H, L, idx = [], [], 0
    for c in range(ncol):
        for r in range(maxr):
            if r < sizes[c]:
                H.append(h[idx]); L.append(l[idx]); idx += 1
            else:
                H.append(Line2D([], [], linestyle="none", marker="none")); L.append("")
    ax.legend(H, L, ncol=ncol, **kw)


def fig_key(g):
    # ★near-square(가로 약간 김): 과-landscape(6.6) 교정 → box ≈ 정사각·slightly wide.
    fig, ax = plt.subplots(figsize=(5.3, 5.0))
    for m in ["beam", "greedy", "value_fiedler", "random"]:
        x, y, e = _series(g, m)
        ax.plot(x, y, marker=MRK[m], color=COL[m], label=m, zorder=3)
        ax.fill_between(x, y - e, y + e, color=COL[m], alpha=0.15, lw=0, zorder=1)
    _band_axes(ax, "target satisfaction (%)"); ax.set_ylim(-3, 103)
    ax.set_box_aspect(0.85)                                   # ★데이터 박스 비율 고정(=fig_all과 동일, near-square·가로 약간 김)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=4, frameon=False, columnspacing=1.1)
    fig.tight_layout(); p = RES / "fig_ceiling_key.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_all(g):
    fig, ax = plt.subplots(figsize=LINE_FS)
    order = ["random", "bc", "dagger", "scst", "ppo", "reinforce", "value_none", "value_fiedler", "greedy", "beam"]
    for m in order:
        x, y, e = _series(g, m)
        key = m in ("random", "greedy", "beam")
        ax.plot(x, y, marker=MRK.get(m), color=COL[m], label=m, lw=2.4 if key else 1.6,
                alpha=1.0 if key else 0.9, zorder=4 if key else 3, markersize=6.5 if key else 4.5)
        ax.fill_between(x, y - e, y + e, color=COL[m], alpha=0.10, lw=0, zorder=1)  # ★각 방법 error 영역
    _band_axes(ax, "target satisfaction (%)"); ax.set_ylim(-3, 103)
    ax.set_box_aspect(0.85)                                   # ★fig_key와 동일 박스 비율
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=4, frameon=False,
              columnspacing=1.0, handlelength=1.4, fontsize=11)
    fig.tight_layout(); p = RES / "fig_ceiling_all.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_niche(g):
    # ★2차 감축(2026-08-07): 세로 4.7→3.9(~17%↓) + 폰트 한 단계 상향(임베드 0.44→0.42 보상).
    with plt.rc_context({"axes.labelsize": 16, "xtick.labelsize": 15, "ytick.labelsize": 15}):   # 0.45\linewidth 임베드(2026-08-28 감사)
        fig, ax = plt.subplots(figsize=(5.3, 3.4))
        _, yr, er = _series(g, "random"); xv, yv, ev = _series(g, "value_fiedler")
        d = yv - yr; de = np.sqrt(er**2 + ev**2)
        ax.axhline(0, color="#999", lw=1.0, ls="--", zorder=1)
        ax.plot(xv, d, marker="D", color=COL["value_fiedler"], zorder=3, label="value − random")
        ax.fill_between(xv, d - de, d + de, color=COL["value_fiedler"], alpha=0.18, lw=0, zorder=2)
        _band_axes(ax, "value − random (pp)")   # ★legend 제거(단일 series=y축 라벨과 중복, peak 텍스트와 겹침 방지)
        fig.tight_layout(); p = RES / "fig_niche.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_forest():
    """Forest plot: headline paired delta 8건(mean+95% CI, pp) — main tab:stats와 동일 수치.
    원천: exp_d5_28_stats.csv(d5_13 통일벤치·d5_19 mix3feas) + exp_d5_19_p0plus_N800_k6_seed*.csv
    (N800은 10-seed paired, tab:stats 프로토콜과 동일: seed-내 target 평균 후 seed-수준 paired + bootstrap CI)."""
    f = RES / "exp_d5_28_stats.csv"
    if not f.exists(): return None
    d = pd.read_csv(f)
    d["comparison"] = d["comparison"].str.replace("−", "-")

    def _row(src, band, comp):
        r = d[(d["source"] == src) & (d["band"] == band) & (d["comparison"] == comp)].iloc[0]
        return float(r["mean"]), float(r["ci_lo"]), float(r["ci_hi"])

    fs = glob.glob(str(RES / "exp_d5_19_p0plus_N800_k6_seed*.csv"))
    if not fs: return None
    dn = pd.concat([pd.read_csv(x) for x in fs], ignore_index=True)
    pv = dn[dn["band"] == "u0.4"].pivot_table(index="seed", columns="method", values="sat_rate")
    diff = (pv["value_fiedler"] - pv["random"]).values
    rng = np.random.default_rng(0)
    bs = rng.choice(diff, (20000, diff.size), replace=True).mean(axis=1)   # 20k resamples = tab:stats 프로토콜(App A)과 동일
    n800 = (float(diff.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))

    # (label, (mean, lo, hi), color, marker); 그룹: 니치 3 / search 참조 2 / PE 효과 1 / 니치 경계 밖 2
    rows = [
        ("value $-$ random ($u{=}0.6$)", _row("d5_13", "u0.6", "value-random(niche)"), COL["value_none"], "v"),
        ("value $-$ random ($u{=}0.4$)", _row("d5_13", "u0.4", "value-random(niche)"), COL["value_none"], "v"),
        ("value $-$ random ($u{=}0.3$)", _row("d5_13", "u0.3", "value-random(niche)"), COL["value_none"], "v"),
        ("greedy $-$ random ($u{=}0.4$)", _row("d5_13", "u0.4", "greedy-random"), COL["greedy"], "o"),
        ("beam $-$ greedy ($u{=}0.4$)", _row("d5_13", "u0.4", "beam-greedy"), COL["beam"], "s"),
        ("value$_{\\mathrm{PE}}$ $-$ value ($u{=}0.4$)", _row("d5_13", "u0.4", "fiedlerPE 효과"), COL["value_fiedler"], "D"),
        ("value$_{\\mathrm{PE}}$ $-$ random ($N{=}800$)", n800, COL["value_fiedler"], "D"),
        ("value$_{\\mathrm{PE}}$ $-$ random (mixed)", _row("d5_19", "N200_mix3feas:u0.4", "value-random(niche)"), COL["value_fiedler"], "D"),
    ]
    gaps = [0, 0, 0, 1, 0, 1, 1, 0]                          # 그룹 경계 앞 여백(행 index별)
    ys, y = [], 0.0
    for gp in gaps:
        y -= 0.45 * gp
        ys.append(y); y -= 1.0

    # ★가로 배너형(사용자 지시 2026-08-07): 세로 최소·정보밀도 최대·legend 없음.
    #   유의(CI가 0 제외)=채운 마커, 비유의=빈 마커(캡션이 설명). 4-spine 전체 박스(프로토콜 [0]).
    #   폰트는 축소 임베드(~0.66\linewidth) 대비 확대(프로토콜 [4] _bigfonts 취지).
    with plt.rc_context({"axes.labelsize": 19, "xtick.labelsize": 17, "ytick.labelsize": 17}):   # 0.55\linewidth 인쇄용(2026-08-28)
        fig, ax = plt.subplots(figsize=(8.2, 2.8), constrained_layout=True)
        ax.axvline(0, color="#999", lw=1.0, ls="--", zorder=1)
        for (lab, (m, lo, hi), c, mk), yy in zip(rows, ys):
            sig = lo > 0 or hi < 0
            ax.errorbar([m], [yy], xerr=[[m - lo], [hi - m]], fmt="none", ecolor=c,
                        capsize=2.6, elinewidth=1.8, zorder=2)
            ax.plot([m], [yy], marker=mk, color=c, markersize=6.5,
                    markerfacecolor=c if sig else "white", markeredgecolor=c,
                    markeredgewidth=1.4, zorder=3)
            ax.annotate(f"{m:+.1f}".replace("-", "−"), (hi, yy), xytext=(5, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=15.5, color="#333")
        ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows])
        ax.set_ylim(min(ys) - 0.7, max(ys) + 0.7)
        xmax = max(r[1][2] for r in rows)
        ax.set_xlim(min(r[1][1] for r in rows) - 2.5, xmax + 0.36 * (xmax + 12))   # wider box so the +46.5 label clears the right spine   # 우측 여유: 4-spine 박스와 값 주석 비겹침
        ax.set_xlabel("$\\Delta$ satisfaction (pp)")
        ax.grid(False); ax.tick_params(width=1.1, length=4)
        p = RES / "fig_forest.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_t34():
    f = RES / "exp_d5_38_t34_summary.csv"
    if not f.exists(): return None
    d = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=LINE_FS)
    style = {"std": (COL["greedy"], "o", "std"), "spec_tight": (COL["value_none"], "s", "λ₂ tight"),
             "clus_tight": (COL["beam"], "^", "C tight"), "q_tight": (COL["bc"], "v", "Q tight"),
             "r_tight": (COL["value_fiedler"], "D", "r tight (killer)")}
    for prof, (c, mk, lab) in style.items():
        sub = d[d.profile == prof].set_index("method")
        if "random" not in sub.index or "value_fiedler" not in sub.index: continue
        y = [sub.loc["value_fiedler", b] - sub.loc["random", b] for b in BANDS]
        ax.plot([BV[b] for b in BANDS], y, marker=mk, color=c, label=lab, zorder=3)
    ax.axhline(0, color="#999", lw=1.0, ls="--")
    _band_axes(ax, "value − random (pp)")
    ax.legend(loc="upper left", frameon=False, title="TOL profile")     # ★그래프 침범 방지: 좌상단(느슨 band=값 낮음)
    fig.tight_layout(); p = RES / "fig_t34_unimodal.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def _gap_table():
    """p0plus + largeN summary → (N,kbar,band, gap=greedy−random, gap_se). mix3 제외."""
    fs = [RES / "exp_d5_19_p0plus_summary.csv", RES / "exp_d5_19_largeN_summary.csv"]
    d = pd.concat([pd.read_csv(f) for f in fs if f.exists()], ignore_index=True)
    d = d[~d["regime"].str.contains("mix3")]
    sat = d.pivot_table(index=["N", "kbar", "band"], columns="method", values="sat_rate")
    se = d.pivot_table(index=["N", "kbar", "band"], columns="method", values="sat_rate_se")
    out = pd.DataFrame(index=sat.index)
    out["gap"] = sat.get("greedy", 0) - sat.get("random", 0)
    out["gap_se"] = np.sqrt(se.get("greedy", 0)**2 + se.get("random", 0)**2)
    return out.reset_index()


def fig_gen_vsN():
    """★일반화 (분리1): gap vs N을 ⟨k⟩=4/6/8 3곡선(u0.3). ±SE. (a)(b) 라벨 없음=논문서 유연 배치."""
    t = _gap_table()
    if not len(t): return None
    band = "u0.3"; kcol = {4: COL["value_fiedler"], 6: COL["greedy"], 8: COL["beam"]}
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for k in [4, 6, 8]:
        s = t[(t.kbar == k) & (t.band == band)].sort_values("N")
        if not len(s): continue
        ax.errorbar(s["N"], s["gap"], yerr=s["gap_se"], marker="o", color=kcol[k], label=f"⟨k⟩={k}",
                    capsize=2.5, elinewidth=0.8, capthick=0.8, lw=2.0, markersize=5)
    ax.set_xscale("log"); ax.set_xticks([100, 200, 400, 800, 2000]); ax.set_xticklabels([100, 200, 400, 800, 2000], rotation=35, ha="right"); ax.xaxis.set_minor_locator(plt.NullLocator())   # 1600 라벨 겹침 제거
    ax.set_xlabel("graph size $N$  (band $u$0.3)"); ax.set_ylabel("greedy − random gap (pp)")
    ax.grid(False); ax.tick_params(width=1.1, length=5); ax.set_ylim(0, 65); ax.set_box_aspect(0.85)
    ax.legend(loc="upper right", frameon=False, title="mean degree", fontsize=12)
    ax.text(0.5, 0.03, "gap compresses at large $N$ (all ⟨k⟩)", transform=ax.transAxes, fontsize=10.5, color="#555", ha="center")
    fig.tight_layout(); p = RES / "fig_gen_vsN.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_gen_vskbar():
    """★일반화 (분리2): gap vs ⟨k⟩를 소N(200) vs 대N(1200)로 — ⟨k⟩-의존이 N에 따라 변함. ±SE. (a)(b) 없음."""
    t = _gap_table()
    if not len(t): return None
    band = "u0.3"; ncol = {200: "#E64B35", 1200: "#3C5488", 2000: "#00A087"}
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    for N in [200, 1200, 2000]:
        s = t[(t.N == N) & (t.band == band)].sort_values("kbar")
        if not len(s): continue
        ax.errorbar(s["kbar"], s["gap"], yerr=s["gap_se"], marker="s", color=ncol[N], label=f"N={N}",
                    capsize=2.5, elinewidth=0.8, capthick=0.8, lw=2.0, markersize=5)
    ax.set_xticks([4, 6, 8]); ax.set_xlabel("mean degree ⟨k⟩  (band $u$0.3)"); ax.set_ylabel("greedy − random gap (pp)")
    ax.grid(False); ax.tick_params(width=1.1, length=5); ax.set_ylim(0, 65); ax.set_box_aspect(0.85)
    ax.legend(loc="upper right", frameon=False, title="graph size", fontsize=12)
    fig.tight_layout(); p = RES / "fig_gen_vskbar.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_pr_generator():
    """생성기별 participation ratio(유효차원). soft_rgg/rgg 최고(독립), naive pool 붕괴. 데이터=div_summary."""
    f = RES / "exp_d5_14_div_summary.csv"
    if not f.exists(): return None
    d = pd.read_csv(f)
    d = d[d["set"] != "ws_only"].copy().sort_values("participation_ratio").reset_index(drop=True)
    ws_pr = d[d["set"] == "ws"]["participation_ratio"].iloc[0] if (d["set"] == "ws").any() else None
    def _c(s):
        if s == "ws": return COL["random"]
        if s in ("soft_rgg", "rgg"): return COL["beam"]
        if "POOL" in s or "ALL" in s: return "#E8A33D"
        return COL["greedy"]
    colors = [_c(s) for s in d["set"]]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(range(len(d)), d["participation_ratio"], 0.72, color=colors, zorder=3)
    for i, v in enumerate(d["participation_ratio"]):
        ax.annotate(f"{v:.2f}", xy=(i, v + 0.03), ha="center", fontsize=9.5)
    if ws_pr: ax.axhline(ws_pr, color="#999", ls="--", lw=1.1)
    ax.grid(False); ax.set_xticks(range(len(d)))
    ax.set_xticklabels(d["set"], rotation=40, ha="right", fontsize=9.5)
    ax.set_ylabel("participation ratio (eff. dim)"); ax.tick_params(width=1.1, length=5); ax.set_ylim(0, 3.2)
    fig.tight_layout(); p = RES / "fig_pr_generator.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_mix3_vs_ws_feas():
    """독립-균일 5D 타깃의 feasibility(% at 2x/3x/5x tol) — 대부분 infeasible(Cheeger 벽). 데이터=directfeas."""
    f = RES / "exp_d5_14_div_directfeas.csv"
    if not f.exists(): return None
    d = pd.read_csv(f).iloc[0]
    tols = ["2×", "3×", "5×"]; vals = [d["feasible_pct_2x"], d["feasible_pct_3x"], d["feasible_pct_5x"]]
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.bar(range(3), vals, 0.6, color=COL["value_fiedler"], zorder=3)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.1f}%", xy=(i, v + 0.08), ha="center", fontsize=12, color=COL["value_fiedler"])
    ax.grid(False); ax.set_xticks(range(3)); ax.set_xticklabels([f"{t} tol" for t in tols])
    ax.set_ylabel("feasible fraction (%)"); ax.tick_params(width=1.1, length=5); ax.set_ylim(0, max(vals)*1.35)
    ax.annotate(f"~98% infeasible\n(volume gain mix vs ws: {d['feasible_volume_gain_mixed_vs_ws']:.0f}×)",
                xy=(1, max(vals)*0.7), ha="center", fontsize=11, color="#555")
    fig.tight_layout(); p = RES / "fig_mix3_vs_ws_feas.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_pr_targetset():
    """타깃 SET별 participation ratio. mix3 feasible(2.23)>WS(1.49)>mix3 all/infeasible. feasibility 필터가 다양성↑.
    값=div_summary(mix3feas)+타깃재실험 문서(WS1.49·feas2.23·all1.23·infeas1.20); 단일 CSV 부재로 문서값 사용."""
    sets = [("WS\n(baseline)", 1.49, COL["random"]), ("mix3\nfeasible", 2.23, COL["beam"]),
            ("mix3\nall", 1.23, COL["greedy"]), ("mix3\ninfeasible", 1.20, COL["value_fiedler"])]
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.bar(range(4), [s[1] for s in sets], 0.66, color=[s[2] for s in sets], zorder=3)
    for i, s in enumerate(sets): ax.annotate(f"{s[1]:.2f}", xy=(i, s[1] + 0.05), ha="center", fontsize=12)
    ax.axhline(1, color="#aaa", ls=":", lw=1.1); ax.axhline(5, color="#aaa", ls=":", lw=1.1)
    ax.text(3.3, 5.05, "5 = independent", fontsize=9.5, color="#777", ha="right")
    ax.text(3.3, 1.08, "1 = collinear", fontsize=9.5, color="#777", ha="right")
    ax.grid(False); ax.set_xticks(range(4)); ax.set_xticklabels([s[0] for s in sets], fontsize=11)
    ax.set_ylabel("participation ratio (eff. dim)"); ax.tick_params(width=1.1, length=5); ax.set_ylim(0, 5.4)
    fig.tight_layout(); p = RES / "fig_pr_targetset.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_actions_feasibility():
    """대체 action(A0 swap/A1 +rewire/A2 +add-del)이 feasibility 넓히나. ws↑but mix3 벽 그대로(Cheeger 구조적)."""
    f = RES / "exp_d5_16_act_summary.csv"
    if not f.exists(): return None
    d = pd.read_csv(f)
    acts = ["A0_swap", "A1_rewire", "A2_adddel"]; labs = ["A0\nswap", "A1\n+rewire", "A2\n+add/del"]
    x = np.arange(3); w = 0.38
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    for i, (src, c) in enumerate([("ws", COL["random"]), ("mix3", COL["value_fiedler"])]):
        vals = [d[(d["source"] == src) & (d["action_set"] == a)]["feasible_pct"].mean() for a in acts]
        ax.bar(x + (i - 0.5)*w, vals, w, color=c, label=src, zorder=3)
        for xi, v in zip(x + (i - 0.5)*w, vals):
            ax.annotate(f"{v:.0f}", xy=(xi, v + 1.5), ha="center", fontsize=11, color=c)
    ax.grid(False); ax.set_xticks(x); ax.set_xticklabels(labs, fontsize=12)
    ax.set_ylabel("feasible % (reach $u$1.0)"); ax.tick_params(width=1.1, length=5); ax.set_ylim(0, 108)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False, ncol=2, title="target source")
    fig.tight_layout(); p = RES / "fig_actions_feasibility.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_binding_mechanism():
    """어느 metric이 binding(병목)인가 — bind_X 빈도. ★r이 최빈=r-binding(Lemma2, ΔR²-vs-N 기전). 데이터=exp_d5_23."""
    fs = sorted(glob.glob(str(RES / "exp_d5_23_binding_*seed*.csv")))
    if not fs: return None
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    mets = [("bind_C", "clustering"), ("bind_L", "avg path len"), ("bind_Q", "modularity"),
            ("bind_lam2", "lambda2"), ("bind_r", "assortativity (r)")]
    vals = [(lab, d[col].mean()) for col, lab in mets]
    vals.sort(key=lambda x: x[1])
    labs = [v[0] for v in vals]; ys = [v[1]*100 for v in vals]
    colors = [COL["value_fiedler"] if "assort" in l else COL["greedy"] for l in labs]
    fig, ax = plt.subplots(figsize=(5.8, 4.3))
    ax.barh(range(len(labs)), ys, color=colors, zorder=3)
    for i, v in enumerate(ys): ax.annotate(f"{v:.0f}%", xy=(v + 0.6, i), va="center", fontsize=11)
    ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=12)
    ax.grid(False); ax.set_xlabel("binding frequency (%)"); ax.tick_params(width=1.1, length=5)
    ax.annotate("r binds most\n(learning killer)", xy=(max(ys), len(labs)-1), xytext=(max(ys)*0.45, len(labs)-1.9),
                fontsize=11, color=COL["value_fiedler"], arrowprops=dict(arrowstyle="->", color=COL["value_fiedler"], lw=1.2))
    fig.tight_layout(); p = RES / "fig_binding_mechanism.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_p0plus_band_curves():
    """P0+: value − random vs band, N=100∼2000 각 곡선(⟨k⟩=6). 니치가 N↑서 하강·평평해짐."""
    fs = [RES / "exp_d5_19_p0plus_summary.csv", RES / "exp_d5_19_largeN_summary.csv"]
    fs = [f for f in fs if f.exists()]
    if not fs: return None
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)   # ★대형N(1200/1600/2000) 병합
    d = d[(~d["regime"].str.contains("mix3")) & (d["kbar"] == 6)]     # ★순수 N-스케일(⟨k⟩=6, mix3 제외)
    piv = d.pivot_table(index=["N", "band"], columns="method", values="sat_rate").reset_index()
    piv_se = d.pivot_table(index=["N", "band"], columns="method", values="sat_rate_se").reset_index()
    # ★전 N(100∼2000, ⟨k⟩=6) 그라디언트 + subtle SE fill(오차막대 대신 = 깔끔). 니치가 N↑서 0으로 수렴.
    import matplotlib.cm as cm
    Ns = sorted(piv["N"].unique())
    fig, ax = plt.subplots(figsize=LINE_FS)
    ax.axhline(0, color="#999", lw=1.0, ls="--", zorder=1)
    for i, N in enumerate(Ns):
        s = piv[piv["N"] == N].set_index("band").reindex(BANDS)
        sse = piv_se[piv_se["N"] == N].set_index("band").reindex(BANDS)
        x = np.array([BV[b] for b in BANDS]); y = (s["value_fiedler"] - s["random"]).values
        e = np.sqrt(sse["value_fiedler"].values**2 + sse["random"].values**2)
        c = cm.viridis(0.88 * i / (len(Ns) - 1))
        ax.plot(x, y, marker="o", color=c, label=f"N={N}", zorder=3 + i, markersize=3.8, lw=1.8)
        ax.fill_between(x, y - e, y + e, color=c, alpha=0.09, lw=0, zorder=2)
    _band_axes(ax, "value − random (pp)")
    _legend_balanced(ax, ncol=3, loc="upper right", frameon=False, columnspacing=0.9, handlelength=1.2, fontsize=10.5)
    fig.tight_layout(); p = RES / "fig_p0plus_band_curves.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_regime_heatmap():
    """regime(N×⟨k⟩·mixed) × 12band value−random 다이버징 heatmap — 구 tab:p0plus 대체(fig:p0plus).
    행=논문 표와 동일 17개(소중형 8 + †대형N 9, per-seed raw에서 정확 집계), 열=u1.0→0.1(loose→tight).
    0 중심 파랑(음)-흰-빨강(양, npg 톤), 셀 수치 병기, † 행 위 구분선. raw 수치는 supplementary."""
    fs = [RES / "exp_d5_19_p0plus_raw.csv", RES / "exp_d5_19_largeN_raw.csv"]
    if not all(f.exists() for f in fs): return None
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    # per-seed paired niche → seed 평균 (summary CSV의 이중반올림 ±0.1pp 오차 회피)
    piv = d.pivot_table(index=["regime", "seed", "band"], columns="method", values="sat_rate").reset_index()
    piv["niche"] = piv["value_fiedler"] - piv["random"]
    m = piv.groupby(["regime", "band"])["niche"].mean()
    ROWS = [("N100_k6", "N=100, ⟨k⟩=6"), ("N200_k4", "N=200, ⟨k⟩=4"), ("N200_k6", "N=200, ⟨k⟩=6"),
            ("N200_k8", "N=200, ⟨k⟩=8"), ("N400_k6", "N=400, ⟨k⟩=6"), ("N800_k6", "N=800, ⟨k⟩=6"),
            ("N800_k8", "N=800, ⟨k⟩=8"), ("N200_mix3feas", "mixed family (feasible)")] + \
           [(f"N{n}_k{k}", f"N={n}, ⟨k⟩={k}$^\\dagger$") for n in (1200, 1600, 2000) for k in (4, 6, 8)]
    Z = np.array([[m.loc[(reg, b)] for b in BANDS] for reg, _ in ROWS])
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    cmap = LinearSegmentedColormap.from_list("npg_div", ["#3C5488", "#FFFFFF", "#E64B35"])  # 파랑-흰-빨강
    vmin, vmax = min(-2.0, Z.min()), max(2.0, Z.max())
    norm = TwoSlopeNorm(vcenter=0.0, vmin=vmin, vmax=vmax)
    fig, ax = plt.subplots(figsize=(9.4, 7.6), constrained_layout=True)
    im = ax.imshow(Z, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
    # 셀 경계(흰 배경과 0 근처 셀 구분) + † 대형N 구분선
    ax.set_xticks(np.arange(-0.5, 12, 1), minor=True); ax.set_yticks(np.arange(-0.5, len(ROWS), 1), minor=True)
    ax.grid(which="minor", color="#DDDDDD", lw=0.6); ax.tick_params(which="minor", length=0)
    ax.axhline(7.5, color="#333333", lw=1.6)
    # 셀 수치 병기(소형): 짙은 셀만 흰 글자
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            v = Z[i, j]
            frac = abs(norm(v) - 0.5) * 2
            ax.text(j, i, f"{v:+.1f}" if abs(v) >= 0.05 else "0.0", ha="center", va="center",
                    fontsize=12.5, color="white" if frac > 0.62 else "#222222")   # 전폭 인쇄용(2026-08-28)
    ax.set_xticks(range(12)); ax.set_xticklabels([f"{BV[b]:g}" for b in BANDS])
    ax.set_yticks(range(len(ROWS))); ax.set_yticklabels([lab for _, lab in ROWS], fontsize=12)
    ax.set_xlabel("band tolerance $u$  (loose → tight)")
    ax.tick_params(width=1.1, length=5)
    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("value − random (pp)"); cb.outline.set_linewidth(1.1)
    p = RES / "fig_regime_heatmap.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_scale_sat():
    """R² + 정책 만족률 vs 모델 크기(2-1·2-3). R²는 스케일↑서 붕괴, 정책 sat은 random 수준·greedy 도달 못함."""
    f = RES / "exp_d5_43_scalesat.csv"
    if not f.exists(): return None
    d = pd.read_csv(f).sort_values("n_params")
    x = d["n_params"].values / 1e6
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.axhline(d["random_sat"].iloc[0], color=COL["random"], ls="--", lw=1.3, label="random")
    ax.axhline(d["greedy_sat"].iloc[0], color=COL["greedy"], ls="--", lw=1.3, label="greedy")
    ax.plot(x, d["policy_sat"], marker="o", color=COL["value_fiedler"], zorder=3, label="scorer policy")
    ax.set_xscale("log"); ax.set_xlabel("model size (M params, log)"); ax.set_ylabel("target satisfaction @$u$0.4 (%)")
    ax.grid(False); ax.tick_params(width=1.1, length=5); ax.set_ylim(0, 108)
    ax2 = ax.twinx(); ax2.plot(x, d["r2"], marker="s", color=COL["beam"], lw=1.6, alpha=0.8, label="R² (right)")
    ax2.set_ylabel("R² (label regression)", color=COL["beam"]); ax2.tick_params(axis="y", colors=COL["beam"], labelsize=13)
    ax2.spines["right"].set_color(COL["beam"]); ax2.set_ylim(-0.15, 0.7)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), ncol=4, frameon=False, fontsize=12)
    fig.tight_layout(); p = RES / "fig_scale_sat.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_niche_vs_N():
    """★학습 niche(value − random) vs N을 여러 band(u0.4/0.3/0.2)로 — 추세 명확화. ±SE fill 병기.
    회색 large-N 음영/텍스트 제거(사용자 요청). ⟨k⟩=6. N100-800은 10seed·대형N은 4seed."""
    fs = [RES / "exp_d5_19_p0plus_summary.csv", RES / "exp_d5_19_largeN_summary.csv"]
    d = pd.concat([pd.read_csv(f) for f in fs if f.exists()], ignore_index=True)
    d = d[(~d["regime"].str.contains("mix3")) & (d["kbar"] == 6)]
    sat = d.pivot_table(index=["N", "band"], columns="method", values="sat_rate")
    se = d.pivot_table(index=["N", "band"], columns="method", values="sat_rate_se")
    if "value_fiedler" not in sat.columns: return None
    bands = ["u0.4", "u0.3", "u0.2"]; bcol = {"u0.4": COL["value_fiedler"], "u0.3": COL["greedy"], "u0.2": COL["beam"]}
    # ★2차 감축(2026-08-07): 세로 4.8→4.0(~17%↓) + 폰트 한 단계 상향(임베드 0.44→0.42 보상).
    with plt.rc_context({"axes.labelsize": 16, "xtick.labelsize": 15, "ytick.labelsize": 15}):   # 0.45\linewidth 임베드(2026-08-28 감사)
        fig, ax = plt.subplots(figsize=(5.3, 3.4))
        ax.axhline(0, color="#999", lw=1.0, ls="--", zorder=1)
        for b in bands:
            idx = [(N, b) for N in sorted({n for (n, bb) in sat.index if bb == b})]
            Ns = np.array([i[0] for i in idx])
            niche = np.array([sat.loc[i, "value_fiedler"] - sat.loc[i, "random"] for i in idx])
            nse = np.array([np.sqrt(se.loc[i, "value_fiedler"]**2 + se.loc[i, "random"]**2) for i in idx])
            ax.plot(Ns, niche, marker={"u0.4": "o", "u0.3": "s", "u0.2": "^"}[b], color=bcol[b], zorder=3, label=f"$u{{=}}${b[1:]}", markersize=6)   # 마커 구분(흑백 인쇄)
            ax.fill_between(Ns, niche - nse, niche + nse, color=bcol[b], alpha=0.13, lw=0, zorder=2)
        ax.set_xscale("log"); ax.set_xticks([100, 200, 400, 800, 2000]); ax.set_xticklabels([100, 200, 400, 800, 2000]); ax.xaxis.set_minor_locator(plt.NullLocator())   # 수평 라벨(2026-08-28)
        ax.grid(False); ax.set_xlabel("graph size $N$  (⟨k⟩=6, log)"); ax.set_ylabel("value − random (pp)")  # ★niche 삭제: 세로 4.0에서 긴 ylabel 잘림
        ax.tick_params(width=1.1, length=5)
        ax.legend(loc="lower left", frameon=False, fontsize=14)   # ★좌하단(사용자 요청); 제목 "band" 제거(선과 겹침)
        fig.tight_layout(); p = RES / "fig_p0plus_niche_vs_N.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_gap_vs_N():
    """★greedy − random gap vs N을 여러 band으로 — value−random(niche)과 동일 포맷(대비용).
    gap은 대N서 압축되나 양(+) 유지(niche는 0으로 소멸) = greedy 우위 지속. ⟨k⟩=6."""
    fs = [RES / "exp_d5_19_p0plus_summary.csv", RES / "exp_d5_19_largeN_summary.csv"]
    d = pd.concat([pd.read_csv(f) for f in fs if f.exists()], ignore_index=True)
    d = d[(~d["regime"].str.contains("mix3")) & (d["kbar"] == 6)]
    sat = d.pivot_table(index=["N", "band"], columns="method", values="sat_rate")
    se = d.pivot_table(index=["N", "band"], columns="method", values="sat_rate_se")
    if "greedy" not in sat.columns: return None
    bands = ["u0.4", "u0.3", "u0.2"]; bcol = {"u0.4": COL["value_fiedler"], "u0.3": COL["greedy"], "u0.2": COL["beam"]}
    fig, ax = plt.subplots(figsize=(5.3, 4.8))
    ax.axhline(0, color="#999", lw=1.0, ls="--", zorder=1)
    for b in bands:
        idx = [(N, b) for N in sorted({n for (n, bb) in sat.index if bb == b})]
        Ns = np.array([i[0] for i in idx])
        gap = np.array([sat.loc[i, "greedy"] - sat.loc[i, "random"] for i in idx])
        gse = np.array([np.sqrt(se.loc[i, "greedy"]**2 + se.loc[i, "random"]**2) for i in idx])
        ax.plot(Ns, gap, marker="o", color=bcol[b], zorder=3, label=f"$u${b[1:]}", markersize=5)
        ax.fill_between(Ns, gap - gse, gap + gse, color=bcol[b], alpha=0.13, lw=0, zorder=2)
    ax.set_xscale("log"); ax.set_xticks([100, 200, 400, 800, 2000]); ax.set_xticklabels([100, 200, 400, 800, 2000], rotation=35, ha="right"); ax.xaxis.set_minor_locator(plt.NullLocator())   # 1600 라벨 겹침 제거
    ax.grid(False); ax.set_xlabel("graph size $N$  (⟨k⟩=6, log)"); ax.set_ylabel("greedy − random gap (pp)")
    ax.tick_params(width=1.1, length=5); ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", frameon=False, title="band", fontsize=12)
    fig.tight_layout(); p = RES / "fig_p0plus_gap_vs_N.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_gap_band_curves():
    """★greedy − random vs band, N=100∼2000 그라디언트 — value−random band_curves와 동일 포맷(대비용).
    greedy gap은 대N서도 큰 양(+)(niche는 평평·0). ⟨k⟩=6."""
    fs = [RES / "exp_d5_19_p0plus_summary.csv", RES / "exp_d5_19_largeN_summary.csv"]
    fs = [f for f in fs if f.exists()]
    if not fs: return None
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d = d[(~d["regime"].str.contains("mix3")) & (d["kbar"] == 6)]
    piv = d.pivot_table(index=["N", "band"], columns="method", values="sat_rate").reset_index()
    piv_se = d.pivot_table(index=["N", "band"], columns="method", values="sat_rate_se").reset_index()
    if "greedy" not in piv.columns: return None
    import matplotlib.cm as cm
    Ns = sorted(piv["N"].unique())
    fig, ax = plt.subplots(figsize=LINE_FS)
    ax.axhline(0, color="#999", lw=1.0, ls="--", zorder=1)
    for i, N in enumerate(Ns):
        s = piv[piv["N"] == N].set_index("band").reindex(BANDS)
        sse = piv_se[piv_se["N"] == N].set_index("band").reindex(BANDS)
        x = np.array([BV[b] for b in BANDS]); y = (s["greedy"] - s["random"]).values
        e = np.sqrt(sse["greedy"].values**2 + sse["random"].values**2)
        c = cm.viridis(0.88 * i / (len(Ns) - 1))
        ax.plot(x, y, marker="o", color=c, label=f"N={N}", zorder=3 + i, markersize=3.8, lw=1.8)
        ax.fill_between(x, y - e, y + e, color=c, alpha=0.09, lw=0, zorder=2)
    _band_axes(ax, "greedy − random (pp)")
    _legend_balanced(ax, ncol=3, loc="upper right", frameon=False, columnspacing=0.9, handlelength=1.2, fontsize=10.5)
    fig.tight_layout(); p = RES / "fig_p0plus_gap_band_curves.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


import contextlib


@contextlib.contextmanager
def _bigfonts():
    """0.32\\linewidth 3연도용 폰트 확대(2026-08-06 사용자 지시: 그림3 가독성)."""
    with plt.rc_context({"axes.labelsize": 20, "xtick.labelsize": 17, "ytick.labelsize": 17,
                         "legend.fontsize": 16, "lines.linewidth": 2.4}):
        yield


def fig_gap_peakshift():
    """greedy−random 곡선의 peak가 N↑서 tight로 이동 — 별=per-N peak, in-plot 주석 없음(캡션이 설명).
    ★2026-08-06: 가로 확장·legend 우측 외부(세로 자리 절약, 사용자 지시)."""
    fs = [RES / "exp_d5_19_p0plus_summary.csv", RES / "exp_d5_19_largeN_summary.csv"]
    fs = [f for f in fs if f.exists()]
    if not fs: return None
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d = d[(~d["regime"].str.contains("mix3")) & (d["kbar"] == 6)]
    piv = d.pivot_table(index=["N", "band"], columns="method", values="sat_rate").reset_index()
    import matplotlib.cm as cm
    Ns = sorted(piv["N"].unique())
    fig, ax = plt.subplots(figsize=(6.6, 4.9))
    ax.axhline(0, color="#999", lw=1.0, ls="--", zorder=1)
    for i, N in enumerate(Ns):
        s = piv[piv["N"] == N].set_index("band").reindex(BANDS)
        x = np.array([BV[b] for b in BANDS]); y = (s["greedy"] - s["random"]).values
        c = cm.viridis(0.88 * i / (len(Ns) - 1))
        ax.plot(x, y, marker="o", color=c, label=f"N={N}", zorder=3 + i, markersize=3.8, lw=1.8)
        pk = int(np.nanargmax(y))
        ax.plot([x[pk]], [y[pk]], marker="*", color=c, markersize=15, zorder=20, markeredgecolor="white", markeredgewidth=0.6)
    _band_axes(ax, "greedy − random (pp)")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, fontsize=12,
              handlelength=1.3, borderaxespad=0.2)
    fig.tight_layout(); p = RES / "fig_gap_peakshift.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_r8_loosebands():
    """R8: ★전체 band(느슨 u2.0 → 빡빡 u0.1)로 단봉(unimodal) 전모 표시.
    extra-loose(u2.0/1.5/1.2)=exp_d5_35 loose exp, standard(u1.0→u0.1)=통일벤치(10-seed) 병합 → 이 그림만 봐도 단봉 확인."""
    f = RES / "exp_d5_35_loose_summary.csv"
    if not f.exists(): return None
    dl = pd.read_csv(f).set_index("band")
    rows = []  # (u, greedy−random, value−random, g_se, v_se)
    for b in ["u2.0", "u1.5", "u1.2"]:                        # extra-loose(표준 band 밖) = loose exp (SE 없음→0)
        if b in dl.index:
            rows.append((float(b[1:]), dl.loc[b, "greedy_minus_random"], dl.loc[b, "value_minus_random"], 0.0, 0.0))
    uni = _load_uni()                                        # standard = 10-seed 통일벤치(mean+sem)
    gp = uni.pivot(index="band", columns="method", values="mean")
    sp = uni.pivot(index="band", columns="method", values="sem")
    for b in BANDS:                                           # u1.0 → u0.1
        if b in gp.index and {"greedy", "random", "value_fiedler"} <= set(gp.columns):
            gse = float(np.sqrt(sp.loc[b, "greedy"]**2 + sp.loc[b, "random"]**2))
            vse = float(np.sqrt(sp.loc[b, "value_fiedler"]**2 + sp.loc[b, "random"]**2))
            rows.append((float(b[1:]), gp.loc[b, "greedy"] - gp.loc[b, "random"],
                         gp.loc[b, "value_fiedler"] - gp.loc[b, "random"], gse, vse))
    rows.sort(key=lambda t: -t[0])                            # 느슨(큰 u) → 빡빡(작은 u)
    x = np.array([r[0] for r in rows]); gy = np.array([r[1] for r in rows]); vy = np.array([r[2] for r in rows])
    gse = np.array([r[3] for r in rows]); vse = np.array([r[4] for r in rows])
    fig, ax = plt.subplots(figsize=LINE_FS)
    ax.axhline(0, color="#999", lw=1.0, ls="--", zorder=1)
    ax.plot(x, gy, marker="o", color=COL["greedy"], label="greedy − random", zorder=3)
    ax.fill_between(x, gy - gse, gy + gse, color=COL["greedy"], alpha=0.13, lw=0, zorder=2)   # ★±SE(표준부)
    ax.plot(x, vy, marker="D", color=COL["value_fiedler"], label="value − random", zorder=3)
    ax.fill_between(x, vy - vse, vy + vse, color=COL["value_fiedler"], alpha=0.15, lw=0, zorder=2)
    ax.grid(False); ax.set_xlim(2.15, 0.05); ax.set_xticks([2.0, 1.5, 1.0, 0.6, 0.4, 0.1])  # 0.2 제거(0.1과 겹침)
    ax.set_xlabel("band tolerance $u$  (loose → tight)"); ax.set_ylabel("Δ vs random (pp)")
    ax.tick_params(width=1.1, length=5)
    ax.legend(loc="upper left", frameon=False)               # ★그래프 침범 방지: 좌상단(사용자 요청)
    fig.tight_layout(); p = RES / "fig_r8_loosebands.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_abl_captured():
    """ablation: metric별 BC 포착률=(bc−random)/(greedy−random)×100 (그 metric 포함 subset 평균).
    ★r(assortativity)이 최저=학습 킬러(md: C35·L32·Q31·λ₂24·r11)."""
    f = RES / "exp_d5_12_abl_full31.csv"
    if not f.exists(): return None
    a = pd.read_csv(f)
    denom = (a["u0.4_grd"] - a["u0.4_rnd"]).replace(0, np.nan)
    a["cap"] = (a["u0.4_bc"] - a["u0.4_rnd"]) / denom * 100
    mets = {"clus": "$C$", "avg_": r"$\langle\ell\rangle$", "modu": "$Q$", "spec": r"$\lambda_2$", "asso": "$r$"}
    rows = [(lab, a[a["subset"].str.contains(key, regex=False)]["cap"].mean(), key) for key, lab in mets.items()]
    rows.sort(key=lambda x: -x[1])
    labs = [r[0] for r in rows]; vals = [r[1] for r in rows]
    colors = [COL["value_fiedler"] if r[2] == "asso" else COL["greedy"] for r in rows]
    fig, ax = plt.subplots(figsize=(5.8, 4.3))
    ax.bar(range(len(labs)), vals, 0.62, color=colors, zorder=3)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.0f}", xy=(i, v + 1), ha="center", fontsize=12, color=colors[i])
    ax.grid(False); ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=0, fontsize=14)
    ax.set_ylabel("BC capture rate (%)"); ax.tick_params(width=1.1, length=5); ax.set_ylim(0, max(vals) + 8)
    fig.tight_layout(); p = RES / "fig_abl_captured.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


CORE5 = ["C", "L", "Q", "lam2", "r"]
# ★figure 텍스트는 전부 ASCII/영문(matplotlib DejaVu 폰트에 한글·일부 유니코드 없음 → 박스 깨짐)
NAMES = {"C": "clustering", "L": "avg path len", "Q": "modularity", "lam2": "lambda2", "r": "assortativity",
         "H_deg": "degree entropy", "H_vn": "vonNeumann entropy", "lmax": "spectral radius",
         "GRC": "reaching (hierarchy)", "betw_cent": "betweenness", "deg_hetero": "degree heterog."}


def fig_new_metrics():
    """제외 축 상관: 후보 지표의 기존 5-core 대비 max|corr| (독립=낮음·redundant=높음)."""
    f = RES / "new_metrics_corr.csv"
    if not f.exists(): return None
    d = pd.read_csv(f)
    cand = [c for c in d.columns if c not in CORE5]
    corr = d.corr().abs()
    mx = {c: corr.loc[c, CORE5].max() for c in cand}
    lab = sorted(mx, key=mx.get); val = [mx[c] for c in lab]
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    colors = [COL["beam"] if v < 0.5 else COL["value_fiedler"] for v in val]
    ax.barh(range(len(lab)), val, color=colors, zorder=3)
    ax.axvline(0.5, color="#999", ls="--", lw=1.1)
    ax.set_yticks(range(len(lab))); ax.set_yticklabels([NAMES.get(c, c) for c in lab], fontsize=11.5)
    ax.set_xlim(0, 1.02); ax.grid(False); ax.set_xlabel("max |correlation| vs 5-core metrics")
    ax.tick_params(width=1.1, length=5)
    # ★region 라벨은 막대와 구분되게 진회색(막대 색과 동일 금지)
    ax.text(0.24, 0.3, "independent", color="#333333", fontsize=12, ha="center", style="italic")
    ax.text(0.76, len(lab)-0.7, "redundant", color="#333333", fontsize=12, ha="center", style="italic")
    fig.tight_layout(); p = RES / "fig_new_metrics.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_corr_heatmap():
    """전 지표 상관 히트맵(5-core + 후보). RdBu 발산 컬러맵."""
    f = RES / "new_metrics_corr.csv"
    if not f.exists(): return None
    d = pd.read_csv(f)
    cols = CORE5 + [c for c in d.columns if c not in CORE5]
    M = d[cols].corr().values
    labs = [NAMES.get(c, c) for c in cols]
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols))); ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=10); ax.set_yticklabels(labs, fontsize=10)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{M[i,j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if abs(M[i, j]) > 0.6 else "black")
    ax.axhline(4.5, color="k", lw=1.2); ax.axvline(4.5, color="k", lw=1.2)      # 5-core 구분선
    cb = plt.colorbar(im, fraction=0.046, pad=0.04)
    cb.set_label("Pearson correlation", fontsize=11); cb.ax.tick_params(labelsize=9.5)    # ★colorbar 폰트 축소
    fig.tight_layout(); p = RES / "fig_corr_heatmap.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_dmgg_crossval():
    """E-C DMGG 공식코드 cross-val: 단일-assortativity target 만족률. 공식 DMGG(PPO)=100% 재현,
    우리 REINFORCE 재구현=random 수준 → 아키텍처 탓 아닌 optimizer/예산 차이(R1-Q3 봉쇄)."""
    # 데이터: dmgg_eval_smoke 200/200=100, greedy(reachable)=100, ours REINFORCE reached 0/1≈0, random≈0
    methods = ["greedy\n(true search)", "DMGG official\n(PPO 100K)", "ours reimpl\n(REINFORCE)", "random"]
    sat = [100.0, 100.0, 0.0, 0.0]
    cols = [COL["greedy"], COL["beam"], COL["value_fiedler"], COL["random"]]
    fig, ax = plt.subplots(figsize=(5.6, 4.3))
    bars = ax.bar(range(4), sat, color=cols, zorder=3, width=0.66)
    for i, v in enumerate(sat):
        ax.text(i, v + 2, f"{v:.0f}%", ha="center", fontsize=12, fontweight="bold", color=cols[i])
    ax.set_xticks(range(4)); ax.set_xticklabels(methods, fontsize=11)
    ax.set_ylabel("single-$\\rho$ target satisfaction (%)"); ax.set_ylim(0, 112)
    ax.grid(False); ax.tick_params(width=1.1, length=5)
    # ★핵심 메시지: 아키텍처는 작동(official 100%), 우리 재구현이 약했을 뿐
    ax.annotate("architecture works\n(reimpl under-optimized)", xy=(1, 100), xytext=(1.5, 62),
                fontsize=10.5, color="#444", ha="center",
                arrowprops=dict(arrowstyle="->", color="#999", lw=1.1))
    fig.tight_layout(); p = RES / "fig_dmgg_crossval.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_router_pareto():
    """M4 라우터: 만족률 vs 참-평가 비용(Pareto). router는 greedy 근처 만족률을 훨씬 낮은 비용에 달성,
    oracle이 frontier. cross-protocol 아닌 통일 프로토콜 수치(R3-W2·M4 대응)."""
    f = RES / "exp_d5_30_uni_summary.csv"
    if not f.exists(): return None
    d = pd.read_csv(f)
    meth = {"random": COL["random"], "router": COL["value_fiedler"], "greedy": COL["greedy"], "oracle": COL["beam"]}
    lab = {"random": "random", "router": "router (learned gate)", "greedy": "greedy (true search)", "oracle": "oracle"}
    fig, ax = plt.subplots(figsize=(5.8, 4.3))
    lo = {"random": (5, 6), "router": (8, -14), "greedy": (-4, 9), "oracle": (-8, 9)}  # 라벨 offset(겹침 방지)
    for m, c in meth.items():
        x = d[f"{m}_cost"].mean(); y = d[f"{m}_sat"].mean()
        ax.scatter(x, y, s=140, color=c, zorder=3, edgecolor="white", linewidth=1.2, label=lab[m])
        ax.annotate(lab[m].split(" ")[0], xy=(x, y), xytext=lo[m], textcoords="offset points",
                    fontsize=10.5, color=c, fontweight="bold")
    ax.set_xlabel("true-metric evaluations per step (avg cost)")
    ax.set_ylabel("target satisfaction (%)"); ax.grid(False); ax.tick_params(width=1.1, length=5)
    ax.set_xlim(0, 9); ax.set_ylim(28, 78)
    # ★정직한 평균 스토리: 학습 게이트(router)는 random과 greedy 사이 — 비용 조금 아끼나 만족률 희생. oracle이 frontier.
    ax.annotate("no learned gate reaches\ngreedy/oracle quality", xy=(5.0, 65.2), xytext=(1.3, 50),
                fontsize=10.5, color="#444", ha="left",
                arrowprops=dict(arrowstyle="->", color="#999", lw=1.1))
    fig.tight_layout(); p = RES / "fig_router_pareto.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_eoh_ceiling():
    """EoH LLM 진화: gen별 best agreement@m. seed 0.255→진화 0.260(정체) = 값싼 feature 순위 천장."""
    f = RES / "exp_d5_46_eoh.csv"
    if not f.exists(): return None
    d = pd.read_csv(f).sort_values("gen")
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    ax.plot(d["gen"], d["best_agreement"], marker="o", color=COL["scst"], zorder=3, label="LLM-evolved best")
    ax.axhline(d["best_agreement"].iloc[0], color=COL["random"], ls="--", lw=1.3, zorder=1, label="seed best (gen 0)")
    ax.set_ylim(0.20, 0.32)
    ax.set_xlabel("evolution generation"); ax.set_ylabel("agreement@$m$ vs true-greedy")
    ax.grid(False); ax.tick_params(width=1.1, length=5)
    imp = d["best_agreement"].iloc[-1] - d["best_agreement"].iloc[0]
    ax.annotate(f"plateau: $\\Delta$={imp:+.3f}\n(no real gain)", xy=(d["gen"].iloc[-1], d["best_agreement"].iloc[-1]),
                xytext=(3.0, 0.29), fontsize=11, color="#444", ha="center",
                arrowprops=dict(arrowstyle="->", color="#999", lw=1.1))
    ax.legend(loc="lower right", frameon=False, fontsize=12)
    fig.tight_layout(); p = RES / "fig_eoh_ceiling.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


# ── exp_d5_47 지표개수(5→1) amortizability ────────────────────────────────────
MET_LAB = {"clus": "$C$", "avg_": "⟨ℓ⟩", "modu": "$Q$", "spec": "$λ_2$", "asso": "$r$"}
MET_ORD = ["clus", "avg_", "modu", "spec", "asso"]


def _load_mc():
    f = RES / "exp_d5_47_mc_summary.csv"
    return pd.read_csv(f) if f.exists() else None


def fig_count_niche():
    """지표개수 k × r-in/out별 peak 니치(전 band 최대 value−random). 서브셋 간 mean±SE.
    ★판정: r-in이 전 k서 r-out 위 = 니치는 '국소계산가능 binding(r)' 존재 시에만(조성 지배, 가설과 역방향)."""
    d = _load_mc()
    if d is None: return None
    per = d.groupby("subset_id").apply(
        lambda g: pd.Series({"k": g.k.iloc[0], "has_r": g.has_r.iloc[0], "peak": g.niche.max()}),
        include_groups=False).reset_index()
    fig, ax = plt.subplots(figsize=(5.3, 4.7))
    ax.axhline(0, color="#999", lw=1.0, ls="--", zorder=1)
    sty = {1: (COL["value_fiedler"], "D", "$r$-in (killer 포함)"), 0: (COL["greedy"], "o", "$r$-out")}
    lab = {1: "$r$ included", 0: "$r$ excluded"}
    for hr in (1, 0):
        g = per[per.has_r == hr].groupby("k")["peak"].agg(["mean", "sem", "size"]).reindex(range(1, 6))
        c, mk, _ = sty[hr]
        ax.errorbar(g.index, g["mean"], yerr=g["sem"].fillna(0), marker=mk, color=c, label=lab[hr],
                    capsize=2.5, elinewidth=0.8, capthick=0.8, lw=2.0, markersize=6)
    ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xlabel("number of constrained metrics $k$")
    ax.set_ylabel("peak niche  value − random (pp)")
    ax.grid(False); ax.tick_params(width=1.1, length=5); ax.set_box_aspect(0.85)
    ax.set_ylim(-4, 16)
    ax.legend(loc="upper left", frameon=False, fontsize=12, title="composition")
    fig.tight_layout(); p = RES / "fig_count_niche.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def _ternary_panel(ax, d, hr, ttl, legend):
    """단일 패널: random/value/greedy 만족률 vs k (u0.3). 라벨=우상단(곡선·legend와 비겹침), legend=좌하단."""
    g = d[d.has_r == hr].groupby("k")[["random", "value_fiedler", "greedy"]].agg(["mean", "sem"])
    for m in ("greedy", "value_fiedler", "random"):
        ax.errorbar(g.index, g[(m, "mean")], yerr=g[(m, "sem")].fillna(0), marker=MRK[m], color=COL[m],
                    label=m, capsize=2.5, elinewidth=0.8, capthick=0.8, lw=2.0, markersize=5.5)
    ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xlabel("number of metrics $k$")
    ax.grid(False); ax.tick_params(width=1.1, length=5); ax.set_ylim(0, 103)
    # ★조성 라벨: 우상단 코너(greedy 곡선은 좌상→우중으로 내려가 우상단 y>90 비어 있음)
    ax.text(0.96, 0.94, ttl, transform=ax.transAxes, ha="right", va="top", fontsize=13, color="#444")
    if legend:
        ax.legend(loc="lower left", frameon=False, fontsize=12)


def fig_count_ternary():
    """random/value/greedy 만족률 vs k (u0.3) — greedy 지배가 전 (k,조성) 불변.
    ★논문 subfigure 대비: 2패널 결합본 + r-out/r-in 단일 패널본(각자 legend) 3파일 저장."""
    d = _load_mc()
    if d is None: return None
    d = d[d.band == "u0.3"]
    # (a)(b) 단일 패널 (논문 subfigure용, 각자 legend)
    for hr, ttl, name in ((0, "$r$ excluded", "fig_count_ternary_rout.png"),
                          (1, "$r$ included", "fig_count_ternary_rin.png")):
        fig, ax = plt.subplots(figsize=(5.3, 4.7))
        _ternary_panel(ax, d, hr, ttl, legend=True)
        ax.set_ylabel("target satisfaction (%)  band $u$0.3")
        fig.tight_layout(); fig.savefig(RES / name, dpi=300, bbox_inches="tight"); plt.close(fig)
        print("saved", RES / name)
    # 결합본(md용)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4), sharey=True)
    _ternary_panel(axes[0], d, 0, "$r$ excluded", legend=False)
    _ternary_panel(axes[1], d, 1, "$r$ included", legend=True)
    axes[0].set_ylabel("target satisfaction (%)  band $u$0.3")
    fig.tight_layout(); p = RES / "fig_count_ternary.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_count_bandcurves():
    """니치(value−random) vs band, r-in/r-out 그룹평균(±SE, subset간) — r-in만 mid-tight 단봉,
    r-out은 전 band ≈0(tight서 약한 음수) = '국소계산가능 binding 없으면 니치 없음'의 band-해상 버전."""
    d = _load_mc()
    if d is None: return None
    with _bigfonts():
        fig, ax = plt.subplots(figsize=(5.5, 5.75), constrained_layout=True)   # ★세로 +15%(appendix 가독성)
        ax.axhline(0, color="#999", lw=1.0, ls="--", zorder=1)
        sty = {1: (COL["value_fiedler"], "D", "$r$ included"), 0: (COL["greedy"], "o", "$r$ excluded")}
        for hr in (1, 0):
            g = d[d.has_r == hr].groupby("band").niche.agg(["mean", "sem"])
            g = g.reindex(BANDS)
            x = np.array([BV[b] for b in BANDS])
            c, mk, lab = sty[hr]
            ax.plot(x, g["mean"], marker=mk, color=c, label=lab, zorder=3, markersize=5.5)
            ax.fill_between(x, g["mean"] - g["sem"], g["mean"] + g["sem"], color=c, alpha=0.15, lw=0, zorder=2)
        _band_axes(ax, "value − random (pp)")
        ax.set_xlabel("band tolerance $u$")
        ax.legend(loc="upper left", frameon=False, title="composition")
        p = RES / "fig_count_bandcurves.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_count_kshift():
    """r-in subset만: 니치 vs band를 k=1..5 그라디언트로 — 전역 co-제약이 늘수록 니치 창이
    loose쪽으로 이동·tight끝부터 붕괴(k=1은 u0.1까지 +8 유지, k=5는 u0.35∼0.25 음수)."""
    d = _load_mc()
    if d is None: return None
    import matplotlib.cm as cm
    with _bigfonts():
        fig, ax = plt.subplots(figsize=(5.5, 5.75), constrained_layout=True)   # ★세로 +15%(appendix 가독성)
        ax.axhline(0, color="#999", lw=1.0, ls="--", zorder=1)
        x = np.array([BV[b] for b in BANDS])
        for i, k in enumerate(range(1, 6)):
            g = d[(d.has_r == 1) & (d.k == k)].groupby("band").niche.mean().reindex(BANDS)
            c = cm.viridis(0.88 * i / 4)
            ax.plot(x, g.values, marker=["o", "s", "^", "D", "v"][i], color=c, label=f"$k$={k}", zorder=3 + i, markersize=5, lw=1.9)   # 마커 구분(흑백)
        _band_axes(ax, "value − random (pp)")
        ax.set_xticks([1.0, 0.8, 0.6, 0.4, 0.2])   # 0.1 라벨 생략(0.2와 겹침)
        ax.set_xlabel("band tolerance $u$")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, ncol=5,
                  columnspacing=0.8, handlelength=1.1)
        p = RES / "fig_count_kshift.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_count_scatter():
    """니치 vs headroom(gap) 산점도(31 subset, u0.3) + 그룹별 LSQ 직선 — r-in만 headroom을
    니치로 전환(corr +0.51, 기울기≈포착률), r-out은 gap 40pp서도 니치≈0(corr +0.06)."""
    d = _load_mc()
    if d is None: return None
    d3 = d[d.band == "u0.3"]
    with _bigfonts():
        fig, ax = plt.subplots(figsize=(5.5, 5.75), constrained_layout=True)   # ★세로 +15%(appendix 가독성)
        ax.axhline(0, color="#999", lw=1.0, ls="--", zorder=1)
        sty = {1: (COL["value_fiedler"], "D", "$r$ included"), 0: (COL["greedy"], "o", "$r$ excluded")}
        for hr in (1, 0):
            s = d3[d3.has_r == hr]
            c, mk, lab = sty[hr]
            ax.scatter(s.gap, s.niche, marker=mk, color=c, s=52, zorder=3, label=lab,
                       edgecolor="white", linewidth=0.8)
            b1, b0 = np.polyfit(s.gap, s.niche, 1)
            xs = np.array([s.gap.min(), s.gap.max()])
            ax.plot(xs, b1 * xs + b0, color=c, lw=1.4, ls="-", alpha=0.55, zorder=2)
            r = np.corrcoef(s.gap, s.niche)[0, 1]
            ax.annotate(f"corr {r:+.2f}", xy=(xs[1], b1 * xs[1] + b0), xytext=(4, -3 if hr else -16),
                        textcoords="offset points", fontsize=15, color=c)
        ax.set_xlabel("greedy − random gap (pp)"); ax.set_ylabel("value − random (pp)")
        ax.grid(False); ax.tick_params(width=1.1, length=5)
        ax.set_xlim(-2, 76)
        ax.legend(loc="upper left", frameon=False, title="composition")
        p = RES / "fig_count_scatter.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


def fig_count_binding():
    """binding 히트맵(LOO relief): subset S(행, k≥2)의 지표 m(열) 제거 시 greedy 만족률 상승 pp
    (tight band u0.3/0.25/0.2 평균). 값↑=그 지표가 병목(binding). ★r(asso) 열이 최대 = killer 실증.
    (주: exp_d5_47은 per-step binding 지표를 기록하지 않아, 31 subset 격자의 leave-one-out 차분으로 측정.)"""
    d = _load_mc()
    if d is None: return None
    tb = d[d.band.isin(["u0.3", "u0.25", "u0.2"])].groupby("subset_id")["greedy"].mean()
    meta = d.drop_duplicates("subset_id").set_index("subset_id")
    sets = {i: frozenset(meta.loc[i, "subset"].split("+")) for i in meta.index}
    byset = {v: k for k, v in sets.items()}
    rows = sorted((i for i in sets if len(sets[i]) >= 2),
                  key=lambda i: (len(sets[i]), meta.loc[i, "has_r"], meta.loc[i, "subset"]))
    M = np.full((len(rows), 5), np.nan)
    for ri, i in enumerate(rows):
        for ci, m in enumerate(MET_ORD):
            if m in sets[i]:
                M[ri, ci] = tb[byset[sets[i] - {m}]] - tb[i]
    fig, ax = plt.subplots(figsize=(6.0, 8.6))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=np.nanmax(M), aspect="auto")
    ax.set_xticks(range(5)); ax.set_xticklabels([MET_LAB[m] for m in MET_ORD], fontsize=13)
    ax.set_yticks(range(len(rows)))
    PLAIN = {"clus": "C", "avg_": "⟨ℓ⟩", "modu": "Q", "spec": "λ₂", "asso": "r"}
    ax.set_yticklabels(["+".join(PLAIN[m] for m in MET_ORD if m in sets[i]) for i in rows], fontsize=9)
    for ri in range(len(rows)):
        for ci in range(5):
            if not np.isnan(M[ri, ci]):
                dark = M[ri, ci] > 0.6 * np.nanmax(M)
                ax.text(ci, ri, f"{M[ri, ci]:.0f}", ha="center", va="center", fontsize=8.5,
                        color="white" if dark else "#333")
    ax.set_xlabel("metric removed"); ax.tick_params(width=1.0, length=4)
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02); cb.set_label("greedy sat-rate relief (pp)", fontsize=12)
    fig.tight_layout(); p = RES / "fig_count_binding.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    return p


if __name__ == "__main__":
    g = _load_uni()
    for fn in (fig_key, fig_all, fig_niche):
        print("saved", fn(g))
    for fn in (fig_forest, fig_t34, fig_gen_vsN, fig_gen_vskbar, fig_niche_vs_N, fig_gap_vs_N, fig_p0plus_band_curves, fig_regime_heatmap, fig_gap_band_curves, fig_gap_peakshift, fig_pr_generator, fig_pr_targetset, fig_mix3_vs_ws_feas, fig_actions_feasibility, fig_binding_mechanism, fig_r8_loosebands, fig_abl_captured, fig_new_metrics, fig_corr_heatmap, fig_router_pareto, fig_dmgg_crossval, fig_eoh_ceiling, fig_count_niche, fig_count_ternary, fig_count_binding, fig_count_bandcurves, fig_count_kshift, fig_count_scatter):
        try:
            r = fn()
            if r: print("saved", r)
        except Exception as e:
            print(f"SKIP {fn.__name__}: {e}")


def fig_cost_quadrant():
    """App H: cost/decision (ms, log) vs satisfaction at u=0.4 (unified benchmark).
    Sources: satisfaction = paper Table 1 (tab:main); ms/decision = profiling table (tab:cost):
    random 144, greedy 1048 (8 true evals x 111.5 ms + 156 ms overhead), value(+PE) 972, residual-free ~188.
    beam: computed, 24 true evals/step (width 4 x 6 expansions) x 111.5 + 3x scaled overhead = 3144 ms."""
    # x of the value pair (both 972) and the residual-free cluster (~188) dodged by a few % for marker visibility
    pts = [  # name, ms/decision (plotted), sat@u0.4, color, marker
        ("random",    144, 27.7, COL["random"],        MRK["random"]),
        ("greedy",   1048, 74.2, COL["greedy"],        MRK["greedy"]),
        ("beam",     3144, 83.3, COL["beam"],          MRK["beam"]),
        ("value",     935, 39.2, COL["value_none"],    MRK["value_none"]),
        ("value$_{\\mathrm{PE}}$", 1010, 40.0, COL["value_fiedler"], MRK["value_fiedler"]),
        ("BC",        196, 27.8, COL["bc"],            MRK["bc"]),
        ("DAgger",    178, 29.8, COL["dagger"],        MRK["dagger"]),
        ("SCST",      188, 31.7, COL["scst"],          MRK["scst"]),
        ("PPO",       176, 24.3, COL["ppo"],           MRK["ppo"]),
        ("REINFORCE", 202, 25.8, COL["reinforce"],     MRK["reinforce"]),
        ("GFlowNet",  188, 25.0, "#7876B1",            "p"),
    ]
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    gx, gy = 1048, 74.2
    import matplotlib.patches as _mp
    ax.add_patch(_mp.Rectangle((110, gy), gx - 110, 95 - gy, facecolor="#00A087", alpha=0.08, zorder=0))
    ax.axvline(gx, color="#8C8C8C", lw=1.0, ls="--", zorder=1)
    ax.axhline(gy, color="#8C8C8C", lw=1.0, ls="--", zorder=1)
    for n, x, y, c, m in pts:
        ax.scatter(x, y, s=95, facecolor=c, marker=m, edgecolor="white", linewidth=0.6, zorder=3)
    # right-stacked labels for the residual-free cluster at x=188, with leader lines
    stack = [("SCST", 188, 31.7, 43.0), ("DAgger", 178, 29.8, 36.0), ("BC", 196, 27.8, 29.0),
             ("REINFORCE", 202, 25.8, 22.0), ("GFlowNet", 188, 25.0, 15.0), ("PPO", 176, 24.3, 8.0)]
    for n, xm, y, ylab in stack:
        ax.annotate("", xy=(xm * 1.015, y), xytext=(232, ylab),
                    arrowprops=dict(arrowstyle="-", color="#AAAAAA", lw=0.9, shrinkA=2, shrinkB=1), zorder=2)
        ax.text(238, ylab, n, fontsize=13.5, va="center")
    ax.annotate("random", (144, 27.7), textcoords="offset points", xytext=(0, -22),
                fontsize=13.5, ha="center")
    ax.annotate("greedy", (gx, gy), textcoords="offset points", xytext=(-8, 9), fontsize=13.5, ha="right")
    ax.annotate("beam", (3144, 83.3), textcoords="offset points", xytext=(-2, -18), fontsize=13.5, ha="center")
    ax.annotate("value", (935, 39.2), textcoords="offset points", xytext=(-10, -16), fontsize=13.5, ha="right")
    ax.annotate("value$_{\\mathrm{PE}}$", (1010, 40.0), textcoords="offset points", xytext=(10, 4), fontsize=13.5)
    ax.set_xscale("log"); ax.set_xlim(110, 5200)
    ax.set_xticks([150, 300, 600, 1200, 2400, 4800])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.minorticks_off(); ax.set_ylim(0, 95)
    ax.set_xlabel("cost per decision (ms, log scale)")
    ax.set_ylabel("satisfaction at $u{=}0.4$ (%)")
    ax.grid(False); ax.tick_params(width=1.1, length=5)
    fig.tight_layout(); p = RES / "fig_cost_quadrant.png"; fig.savefig(p, dpi=300, bbox_inches="tight"); plt.close(fig)
    print("saved", p)
