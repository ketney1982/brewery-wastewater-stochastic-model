# Author: Ketney Otto
"""Figure 2 and Figure 4 of the brewery-wastewater study, redrawn from the tables in <repo>/results.

    fig2(repo, out_png)   Figure 2 - Monte Carlo convergence (a), benchmarking against observations (b),
                          peaking factor against the simulation time step (c)
    fig4(repo, out_png)   Figure 4 - decoupling of water efficiency from organic pollution, configuration B2

Both functions read only <repo>/results (Statistical/convergence.csv, Statistical/robustness.csv,
Statistical/paired_differences.csv, Statistical/summary_by_scenario.csv, Benchmarking/benchmark_results.csv).
Axes are placed at fixed pixel positions of the 600-dpi canvas so that the layout of the published figures is kept.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                    # noqa: E402
from matplotlib.lines import Line2D                                # noqa: E402
from matplotlib.patches import Patch, FancyArrowPatch              # noqa: E402
from matplotlib.ticker import MultipleLocator, FuncFormatter, FixedLocator, NullFormatter, NullLocator   # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import figstyle                                                     # noqa: E402
from figstyle import ORANGE, BLUE, NAVY, GREY, LBLUE, BAND          # noqa: E402

DPI = 600
MINUS = "\u2212"
TICK_C = "#444444"


# ----------------------------------------------------------------------------------------------------------------
# helpers
def _style():
    figstyle.apply()
    plt.rcParams.update({
        "font.size": 7, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.72, "xtick.major.width": 0.72, "ytick.major.width": 0.72,
        "xtick.minor.width": 0.72, "ytick.minor.width": 0.72,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "xtick.major.pad": 3.5, "ytick.major.pad": 3.5, "axes.labelpad": 4.0,
        "lines.solid_capstyle": "butt", "lines.dash_capstyle": "butt",
        "mathtext.fontset": "dejavusans",     # the published figures use the default math font (DejaVu Sans)
    })


def _canvas(w_px, h_px):
    return plt.figure(figsize=(w_px / DPI, h_px / DPI), dpi=DPI)


def _axes_px(fig, w_px, h_px, left, top, right, bottom):
    """Axes whose frame lies at the given pixel coordinates (origin top-left)."""
    return fig.add_axes([left / w_px, 1.0 - bottom / h_px, (right - left) / w_px, (bottom - top) / h_px])


def _letter(fig, w_px, h_px, letter, x_px, base_px):
    fig.text(x_px / w_px, 1.0 - base_px / h_px, letter, fontsize=9, fontweight="bold", ha="left", va="baseline",
             color="black")


def _fmt_minus(fmt):
    return FuncFormatter(lambda v, _p: (fmt % v).replace("-", MINUS))


def _read(repo, *parts):
    return pd.read_csv(os.path.join(repo, "results", *parts))


# ================================================================================================================
# FIGURE 4
# ================================================================================================================
# scenario -> (marker, colour, legend label)
_SC4 = {
    "S1": ("o", ORANGE, "S1 water " + MINUS + "10%"),
    "S2": ("s", ORANGE, "S2 water " + MINUS + "20%"),
    "S3": ("D", ORANGE, "S3 water " + MINUS + "30%"),
    "S4": ("^", ORANGE, "S4 CIP reuse"),
    "S5": ("o", BLUE, "S5 yeast 50%"),
    "S6": ("s", BLUE, "S6 yeast 90%"),
    "S7": ("D", BLUE, "S7 beer loss " + MINUS + "25%"),
    "S8": ("o", GREY, "S8 scheduling"),
    "S9": ("s", GREY, "S9 equalisation"),
    "S10": ("P", NAVY, "S10 integrated prevention"),
    "S11": ("X", NAVY, "S11 integrated management"),
}
_ORDER4 = list(_SC4)
_ROWS4C = ["S11", "S10", "S6", "S5", "S7", "S4", "S1", "S2", "S3"]      # panel c, top to bottom
_JOIN4B = [["S1", "S2", "S3"], ["S5", "S6"], ["S10", "S11"]]             # scenarios that differ only in intensity
# label placement in panel b: (ha, dx, dy) with dx, dy in points from the marker to the ink edge / baseline
_LAB4B = {
    "S3": ("left", 7.0, 2.5), "S2": ("left", 6.1, 0.55), "S4": ("right", -5.8, 2.55), "S1": ("left", 5.05, -8.45),
    "S8": ("left", 6.15, 2.55), "S9": ("left", 6.15, -8.4), "S5": ("left", 6.15, -4.35), "S6": ("left", 6.15, -5.35),
    "S7": ("right", -6.9, 2.6), "S11": ("right", -6.0, 2.55), "S10": ("left", 4.05, -10.35),
}
_LABCOL4B = {"S1": ORANGE, "S2": ORANGE, "S3": ORANGE, "S4": ORANGE, "S5": BLUE, "S6": BLUE, "S7": BLUE,
             "S8": GREY, "S9": GREY, "S10": NAVY, "S11": NAVY}
_LEGSCALE = {"o": 1.156, "s": 1.2, "D": 1.18, "^": 1.406, "P": 1.30, "X": 1.25}   # legend marker size / plotted size
_MS = 5.2       # marker size (pt) of the plotted markers
_MEW = 0.6      # white marker edge (pt)


def _marker_ms(mk):
    return {"o": _MS, "s": _MS * 0.96, "D": _MS * 0.975, "^": _MS * 0.91, "P": _MS * 0.90, "X": _MS * 0.98}[mk]


def _scatter_markers(ax, x, y, s, zorder=5):
    mk, col, _ = _SC4[s]
    ax.plot([x], [y], ls="none", marker=mk, ms=_marker_ms(mk), mfc=col, mec="white", mew=_MEW, zorder=zorder,
            clip_on=False)


def fig4(repo, out_png):
    _style()
    W, H = 4297, 2093
    fig = _canvas(W, H)

    pdif = _read(repo, "Statistical", "paired_differences.csv")
    pdif = pdif[pdif["config"] == "B2"]
    summ = _read(repo, "Statistical", "summary_by_scenario.csv")
    summ = summ[summ["config"] == "B2"]

    def pd_(s, ind, col):
        return float(pdif[(pdif["scenario"] == s) & (pdif["indicator"] == ind)][col].iloc[0])

    def sm_(s, ind, col):
        return float(summ[(summ["scenario"] == s) & (summ["indicator"] == ind)][col].iloc[0])

    # ---------------------------------------------------------------- (a) R_water against R_COD
    axa = _axes_px(fig, W, H, 305.5, 172, 1104, 1326.5)
    rw = {s: [sm_(s, "R_water", c) for c in ("median", "P2_5", "P97_5")] for s in _ORDER4}
    rc = {s: [sm_(s, "R_COD", c) for c in ("median", "P2_5", "P97_5")] for s in _ORDER4}
    m = max(max(v[2] for v in rc.values()), max(v[2] for v in rw.values()))
    axa.set_xlim(-0.05 * m, 1.04 * m)
    axa.set_ylim(-0.05 * m, 1.05 * m)
    axa.axvline(0, color=GREY, lw=0.6, zorder=1)
    axa.axhline(0, color=GREY, lw=0.6, zorder=1)
    axa.plot([0, 0.99 * m], [0, 0.99 * m], color=GREY, lw=0.6, ls=(0, (5, 1.5)), zorder=2)
    axa.annotate("1:1", xy=(0.99 * m, 0.99 * m), xytext=(-4.2, 0.9), textcoords="offset points", ha="right",
                 va="center", fontsize=7, color=TICK_C)
    for s in _ORDER4:
        mk, col, _ = _SC4[s]
        (x, xlo, xhi), (y, ylo, yhi) = rw[s], rc[s]
        axa.plot([xlo, xhi], [y, y], color=col, lw=0.75, alpha=0.8, zorder=3, solid_capstyle="butt")
        axa.plot([x, x], [ylo, yhi], color=col, lw=0.75, alpha=0.8, zorder=3, solid_capstyle="butt")
    for s in _ORDER4:
        _scatter_markers(axa, rw[s][0], rc[s][0], s)
    axa.xaxis.set_major_locator(MultipleLocator(0.2))
    axa.yaxis.set_major_locator(MultipleLocator(0.1))
    axa.xaxis.set_major_formatter(_fmt_minus("%.1f"))
    axa.yaxis.set_major_formatter(_fmt_minus("%.1f"))
    axa.set_xlabel("Reduction of SFWC, $R_{water}$")
    axa.set_ylabel("Reduction of SCL, $R_{COD}$")

    # ---------------------------------------------------------------- (b) FWCOD against SFWC
    axb = _axes_px(fig, W, H, 1891.5, 172, 2810, 1326.5)
    bx = {s: [100 * pd_(s, "SFWC", c) for c in ("median_rel", "rel_P2_5", "rel_P97_5")] for s in _ORDER4}
    by = {s: [100 * pd_(s, "FWCOD", c) for c in ("median_rel", "rel_P2_5", "rel_P97_5")] for s in _ORDER4}
    ylo = min(-40.0, 10 * np.floor(min(v[1] for v in by.values()) / 10))
    yhi_data = max(v[2] for v in by.values())
    yhi = 42.0 if yhi_data <= 40 else 10 * np.ceil(yhi_data / 10) + 2
    xlo = min(-25.0, 5 * np.floor(min(v[1] for v in bx.values()) / 5))
    axb.set_xlim(xlo, 4.5)
    axb.set_ylim(ylo, yhi)
    top = max(40.0, 10 * np.ceil(yhi_data / 10))
    axb.axhspan(0, top, color=ORANGE, alpha=0.08, lw=0, zorder=0)
    axb.axhline(0, color=GREY, lw=0.6, zorder=1)
    axb.axvline(0, color=GREY, lw=0.6, zorder=1)
    for grp in _JOIN4B:
        col = _SC4[grp[0]][1]
        axb.plot([bx[s][0] for s in grp], [by[s][0] for s in grp], color=col, lw=1.0, alpha=0.55, zorder=2,
                 solid_capstyle="butt")
    for s in _ORDER4:
        col = _SC4[s][1]
        (x, xl, xh), (y, yl, yh) = bx[s], by[s]
        axb.plot([xl, xh], [y, y], color=col, lw=0.75, alpha=0.55, zorder=3, solid_capstyle="butt")
        axb.plot([x, x], [yl, yh], color=col, lw=0.75, alpha=0.55, zorder=3, solid_capstyle="butt")
    for s in _ORDER4:
        _scatter_markers(axb, bx[s][0], by[s][0], s)
    for s in _ORDER4:
        ha, dx, dy = _LAB4B[s]
        bold = s in ("S1", "S2", "S3", "S4")
        axb.annotate(s, xy=(bx[s][0], by[s][0]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="baseline",
                     fontsize=7, color=_LABCOL4B[s], fontweight="bold" if bold else "normal", zorder=6)
    trans = matplotlib.transforms.blended_transform_factory(axb.transAxes, axb.transData)
    axb.text(0.9674, 33.86, "less water,", transform=trans, ha="right", va="baseline", fontsize=7, color=ORANGE)
    axb.text(0.9674, 27.93, "more concentrated", transform=trans, ha="right", va="baseline", fontsize=7, color=ORANGE)
    axb.xaxis.set_major_locator(MultipleLocator(10))
    axb.yaxis.set_major_locator(MultipleLocator(10))
    axb.xaxis.set_major_formatter(_fmt_minus("%d"))
    axb.yaxis.set_major_formatter(_fmt_minus("%d"))
    axb.set_xlabel("Change in SFWC (%)")
    axb.set_ylabel("Change in FWCOD (%)")

    # ---------------------------------------------------------------- (c) WPDI by scenario
    axc = _axes_px(fig, W, H, 3596.5, 172, 4236, 1326.5)
    wp = {s: [sm_(s, "WPDI", c) for c in ("median", "P2_5", "P97_5")] for s in _ROWS4C}
    lo = min(v[1] for v in wp.values())
    hi = max(v[2] for v in wp.values())
    pad = 0.05 * (hi - lo)
    axc.set_xlim(lo - pad, hi + pad)
    n = len(_ROWS4C)
    axc.set_ylim(-0.38, n - 1 + 0.395)
    axc.axvline(0, color=GREY, lw=0.6, zorder=1)
    labels = []
    for i, s in enumerate(_ROWS4C):
        yy = n - 1 - i
        mk, col, lab = _SC4[s]
        med, l, h = wp[s]
        axc.plot([l, h], [yy, yy], color=col, lw=1.8, alpha=0.45, zorder=3, solid_capstyle="butt")
        axc.plot([med], [yy], ls="none", marker=mk, ms=_marker_ms(mk), mfc=col, mec="white", mew=_MEW, zorder=5)
        labels.append(lab)
    axc.set_yticks(range(n))
    axc.set_yticklabels(labels[::-1], fontsize=7, color=TICK_C)
    axc.tick_params(axis="y", length=0, pad=3.6)
    axc.xaxis.set_major_locator(MultipleLocator(0.25))
    axc.xaxis.set_major_formatter(_fmt_minus("%.2f"))
    axc.set_xlabel("WPDI = $R_{water}$ " + MINUS + " $R_{COD}$")

    # ---------------------------------------------------------------- legend
    handles = []
    for s in _ORDER4:
        mk, col, lab = _SC4[s]
        handles.append(Line2D([], [], ls="none", marker=mk, ms=_marker_ms(mk) * _LEGSCALE[mk], mfc=col, mec=col,
                              mew=0, label=lab))
    leg = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(158 / W, 1 - 1842 / H), ncol=6,
                     handlelength=1.0, handletextpad=0.8, columnspacing=1.40, labelspacing=0.51, borderpad=0,
                     borderaxespad=0, fontsize=7, frameon=False)
    for t in leg.get_texts():
        t.set_color(TICK_C)

    _letter(fig, W, H, "a", 129, 130)
    _letter(fig, W, H, "b", 1691, 130)
    _letter(fig, W, H, "c", 3552, 130)
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)


# ================================================================================================================
# FIGURE 2
# ================================================================================================================
_C2 = "#4D4D4D"                      # ticks, spines and tick labels of Figure 2
from matplotlib.path import Path as _Path    # noqa: E402
# triangle of Figure 2: apex 22 px above and base 19 px below the data point, 43 px wide (600 dpi)
_TRI2 = _Path([(0, 1), (-0.977, -0.864), (0.977, -0.864), (0, 1)], closed=True)
_CFG2 = {"B1": ("o", LBLUE), "B2": ("s", BLUE), "B3": (_TRI2, NAVY)}
_MS2 = {"B1": 4.5, "B2": 4.6, "B3": 5.28}
_MS2A = {"B1": 4.0, "B2": 3.9, "B3": 4.75}     # smaller markers in panel (a)      # marker sizes (pt) of Figure 2a and 2c, no marker edge
_FILL_ALPHA = {"B1": 0.18, "B2": 0.20, "B3": 0.18}
_PALE = 0.38                          # opacity of bars outside the 95% interval

# benchmark rows: group -> [(statistic, label)], rows of one statistic are sorted by benchmark id
_GROUPS2 = [
    ("WATER USE", [("SFWC", "water use"), ("SWWG", "wastewater / water")]),
    ("MEAN COD", [("mean_grab4", "grab composites"), ("mean_comp8h", "8-h composites"),
                  ("mean_comp24h", "daily composites"), ("FWCOD", "held influent")]),
    ("COD VARIABILITY", [("CV_grab4", "grab composites"), ("CV_comp8h", "8-h composites"),
                         ("CV_daily_held36h", "held influent")]),
    ("FLOW PATTERN", [("weekend_weekday_Q", "weekend / weekday flow"), ("Qmaxh_over_mean", "peak / mean flow")]),
    ("DEPARTMENTAL VOLUMES", [("V_brewhouse", "brewhouse"), ("V_fermentation", "fermentation"),
                              ("V_cellar", "cellar")]),
]
# pixel geometry of panel (b) (600-dpi canvas of 4166 x 3591 px)
_B_L, _B_R, _B_T, _B_B = 2352.0, 3686.0, 207.0, 3070.5
_ROW0_PX, _ROW_PX = 352.5, 86.15          # centre of the first row, row pitch
_GROUP_GAP = 2.35                          # distance (in rows) from the last row of a group to the first of the next
_BAR_H, _BAR_OFF = 0.34, 0.1915            # bar height and offset of the bar centres from the row centre (rows)
_BAND_H = 0.836
_CAP_DEC = 0.0169                          # half width of the end cap, decades
_ZERO_X = 0.01206                          # left end of a range bar that extends to zero
_ARROW_TIP, _ARROW_BASE, _ARROW_HALF = 0.01020, 0.01349, 0.255   # arrow head: tip, base (ratio), half height (rows)


def _bench_rows(bench):
    """Ordered list of (group name, [row dicts]) from the benchmark table (normative BM_BAT_* rows are not drawn)."""
    m0 = bench[bench["structure"] == "M0_main"].set_index("benchmark_id")
    m4 = bench[bench["structure"] == "M4"].set_index("benchmark_id")
    out = []
    for gname, stats in _GROUPS2:
        rows = []
        for stat, lab in stats:
            ids = sorted(i for i in m0.index if str(m0.loc[i, "statistic"]) == stat and not str(i).startswith("BM_BAT")
                         and i in m4.index)
            for i in ids:
                rows.append({"id": i, "label": "%s  %s" % (m0.loc[i, "config"], lab),
                             "dagger": str(m0.loc[i, "set"]) == "supplementary", "M0": m0.loc[i], "M4": m4.loc[i]})
        out.append((gname, rows))
    return out


def _bar_geometry(r):
    """Bar description of one row of one structure: ('point'|'range'|'arrow', x_from, x_to, pale)."""
    med, p25, p975 = float(r["model_median"]), float(r["model_P2_5"]), float(r["model_P97_5"])
    obs = r["observed"]
    if pd.notna(obs):
        ratio = float(obs) / med
        return {"kind": "point", "x0": 1.0, "x1": ratio, "pale": not (p25 <= float(obs) <= p975)}
    lo, hi = float(r["obs_low"]), float(r["obs_high"])
    pale = hi < p25 or lo > p975
    if lo <= 0:
        return {"kind": "arrow", "x0": _ZERO_X, "x1": hi / med, "pale": pale}
    return {"kind": "range", "x0": lo / med, "x1": hi / med, "pale": pale}


def fig2(repo, out_png):
    _style()
    plt.rcParams.update({"xtick.color": _C2, "ytick.color": _C2, "axes.edgecolor": _C2})
    W, H = 4166, 3591
    fig = _canvas(W, H)
    from matplotlib.patches import Rectangle, Polygon

    # ---------------------------------------------------------------- (a) convergence of the median SCL
    conv = _read(repo, "Statistical", "convergence.csv")
    axa = _axes_px(fig, W, H, 338.5, 207, 1199, 1299.5)
    for cfg in ("B1", "B2", "B3"):
        d = conv[conv["config"] == cfg].sort_values("K")
        mk, col = _CFG2[cfg]
        axa.fill_between(d["K"], d["SCL"] - 1.96 * d["SCL_se"], d["SCL"] + 1.96 * d["SCL_se"], color=col,
                         alpha=_FILL_ALPHA[cfg], lw=0, zorder=1)
    ends = {}
    for cfg in ("B1", "B2", "B3"):
        d = conv[conv["config"] == cfg].sort_values("K")
        mk, col = _CFG2[cfg]
        axa.plot(d["K"], d["SCL"], color=col, lw=1.15, marker=mk, ms=_MS2A[cfg], mfc=col, mec=col, mew=0,
                 zorder=3, solid_capstyle="round", clip_on=False)
        ends[cfg] = (float(d["K"].iloc[-1]), float(d["SCL"].iloc[-1]))
    kmax = float(conv["K"].max())
    lo = float((conv["SCL"] - 1.96 * conv["SCL_se"]).min())
    hi = float((conv["SCL"] + 1.96 * conv["SCL_se"]).max())
    axa.set_xlim(0, 1.13 * kmax)
    axa.set_ylim(lo - 0.05 * (hi - lo), hi + 0.05 * (hi - lo))
    axa.xaxis.set_major_locator(MultipleLocator(500))
    axa.yaxis.set_major_locator(MultipleLocator(0.05))
    axa.yaxis.set_major_formatter(_fmt_minus("%.2f"))
    axa.set_xlabel("Epistemic draws, K")
    axa.set_ylabel("Median SCL (kg COD hL$^{-1}$)")
    for cfg, dy in (("B1", 11.05), ("B2", 0.0), ("B3", -11.3)):
        mk, col = _CFG2[cfg]
        axa.annotate(cfg, xy=ends[cfg], xytext=(2.9, dy), textcoords="offset points", ha="left", va="center",
                     fontsize=7, color=col)

    # ---------------------------------------------------------------- (c) peaking factor against the time step
    rob = _read(repo, "Statistical", "robustness.csv")
    axc = _axes_px(fig, W, H, 338.5, 1978, 1199, 3070.5)
    steps = [(5, "dt5"), (15, "ref100"), (30, "dt30"), (60, "dt60")]
    vals = {}
    for cfg in ("B1", "B2", "B3"):
        ys = []
        for mins, tag in steps:
            sel = rob[(rob["tag"] == tag) & (rob["config"] == cfg) & (rob["scenario"] == "S0") &
                      (rob["indicator"] == "TPAF_native") & (rob["kind"] == "level")]
            ys.append(float(sel["median"].iloc[0]))
        vals[cfg] = ys
        mk, col = _CFG2[cfg]
        axc.plot([s[0] for s in steps], ys, color=col, lw=1.15, marker=mk, ms=_MS2[cfg], mfc=col, mec=col, mew=0,
                 zorder=3, solid_capstyle="round", clip_on=False)
    allv = [v for ys in vals.values() for v in ys]
    span = max(allv) - min(allv)
    axc.set_xlim(0, 70)
    axc.set_ylim(min(allv) - 0.05 * span, max(allv) + 0.05 * span)
    axc.set_xticks([s[0] for s in steps])
    axc.yaxis.set_major_locator(MultipleLocator(0.5))
    axc.yaxis.set_major_formatter(_fmt_minus("%.1f"))
    axc.set_xlabel("Simulation time step (min)")
    axc.set_ylabel("Peaking factor at the time step")
    for cfg in ("B1", "B2", "B3"):
        mk, col = _CFG2[cfg]
        axc.annotate(cfg, xy=(60, vals[cfg][-1]), xytext=(4.55, 0.0), textcoords="offset points", ha="left",
                     va="center", fontsize=7, color=col)
    for ax in (axa, axc):
        ax.tick_params(colors=_C2)

    # ---------------------------------------------------------------- (b) benchmark deviation bars
    bench = _read(repo, "Benchmarking", "benchmark_results.csv")
    groups = _bench_rows(bench)
    axb = _axes_px(fig, W, H, _B_L, _B_T, _B_R, _B_B)
    axb.set_xscale("log")
    axb.set_xlim(0.01, 30)
    axb.set_ylim((_B_B - _ROW0_PX) / _ROW_PX, (_B_T - _ROW0_PX) / _ROW_PX)
    for sp in ("left", "top", "right"):
        axb.spines[sp].set_visible(False)
    axb.yaxis.set_visible(False)
    axb.patch.set_alpha(0)
    axb.xaxis.set_major_locator(FixedLocator([0.1, 0.3, 1, 3, 10]))
    axb.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["0.1", "0.3", "1", "3", "10"]))
    axb.xaxis.set_minor_locator(matplotlib.ticker.LogLocator(base=10, subs=np.arange(2, 10), numticks=20))
    axb.xaxis.set_minor_formatter(NullFormatter())
    axb.tick_params(axis="x", which="major", length=3.0, width=0.72, color=_C2, labelcolor=_C2, labelsize=7)
    axb.tick_params(axis="x", which="minor", length=1.9, width=0.72, color=_C2)
    cols = {"M0": BLUE, "M4": ORANGE}
    off = {"M0": -_BAR_OFF, "M4": +_BAR_OFF}
    ytrans = matplotlib.transforms.blended_transform_factory(axb.transAxes, axb.transData)
    xf = lambda px: (px - _B_L) / (_B_R - _B_L)
    y = 0.0
    first_group = True
    for gname, rows in groups:
        if not rows:
            continue
        if not first_group:
            y += _GROUP_GAP
        first_group = False
        axb.text(xf(2361.0), y - 66.5 / _ROW_PX, gname, transform=ytrans, ha="left", va="baseline", fontsize=7,
                 fontweight="bold", color=NAVY, clip_on=False)
        for k, r in enumerate(rows):
            yc = y + k
            m0 = r["M0"]
            lo_b = float(m0["model_P2_5"]) / float(m0["model_median"])
            hi_b = float(m0["model_P97_5"]) / float(m0["model_median"])
            axb.add_patch(Rectangle((lo_b, yc - _BAND_H / 2), hi_b - lo_b, _BAND_H, facecolor="#EFEFEF", lw=0,
                                    zorder=1))
            for s in ("M0", "M4"):
                g = _bar_geometry(r[s])
                col = cols[s]
                yb = yc + off[s]
                fc = matplotlib.colors.to_rgba(col, _PALE if g["pale"] else 1.0)
                x0, x1 = min(g["x0"], g["x1"]), max(g["x0"], g["x1"])
                axb.add_patch(Rectangle((x0, yb - _BAR_H / 2), x1 - x0, _BAR_H, facecolor=fc, lw=0, zorder=2))
                if g["kind"] == "point":
                    c0, c1 = g["x1"] * 10 ** (-_CAP_DEC), g["x1"] * 10 ** _CAP_DEC
                    axb.add_patch(Rectangle((c0, yb - _BAR_H / 2), c1 - c0, _BAR_H, facecolor=col, lw=0, zorder=3))
                elif g["kind"] == "arrow":
                    axb.add_patch(Polygon([(_ARROW_TIP, yb), (_ARROW_BASE, yb - _ARROW_HALF),
                                           (_ARROW_BASE, yb + _ARROW_HALF)], closed=True, facecolor=fc, lw=0,
                                          zorder=3))
            axb.text(xf(2323.0), yc + 27.5 / _ROW_PX, r["label"], transform=ytrans, ha="right", va="baseline",
                     fontsize=7, color=_C2, clip_on=False)
            if r["dagger"]:
                axb.text(xf(2375.0), yc + 1.2 / _ROW_PX, "†", transform=ytrans, ha="center", va="center", fontsize=7,
                         color=GREY, clip_on=False, zorder=6)
        y += len(rows) - 1
    axb.axvline(1.0, color=_C2, lw=0.6, zorder=5)
    for txt, xpx in (("← model too high", 1932.0), ("Observed / model median (log)", 2557.5),
                     ("model too low →", 3595.0)):
        fig.text(xpx / W, 1 - 3291.0 / H, txt, fontsize=8, color="#222222", ha="left", va="baseline")

    # legend of panel (b)
    def px_rect(x0, y0, x1, y1, **kw):
        fig.add_artist(Rectangle((x0 / W, 1 - y1 / H), (x1 - x0) / W, (y1 - y0) / H, transform=fig.transFigure, **kw))

    px_rect(1930, 3350, 2052, 3396, facecolor=BLUE, lw=0)
    px_rect(1930, 3449, 2052, 3495, facecolor=ORANGE, lw=0)
    px_rect(2678.8, 3351.8, 2795.8, 3392.8, facecolor=matplotlib.colors.to_rgba("#4D4D4D", 0.38),
            edgecolor=matplotlib.colors.to_rgba("#4D4D4D", 0.38), lw=0.6)
    px_rect(2677, 3449, 2799, 3495, facecolor="#EFEFEF", lw=0)
    for txt, x, base in (("reference model M0", 2096, 3393), ("structure M4", 2095, 3492.5),
                         ("pale: outside the 95% interval", 2843, 3393), ("95% interval of M0", 2843, 3492.5)):
        fig.text(x / W, 1 - base / H, txt, fontsize=7, color="black", ha="left", va="baseline")

    _letter(fig, W, H, "a", 63, 165)
    _letter(fig, W, H, "b", 1526, 130)
    _letter(fig, W, H, "c", 63, 1937)
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)


# ================================================================================================================
