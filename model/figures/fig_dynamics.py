# Author: Ketney Otto
"""Figure 3 and Figure S2 of the brewery-wastewater study, redrawn from the representative-trajectory data
(results/Aggregated/representative_{events,cycles,series}_B2.csv) written by model/make_figures.py::representative().

    fig3(repo, out_png)   Figure 3  - temporal dynamics, second week of the window, configuration B2
    figS2(repo, out_png)  Figure S2 - discrete-event representation of brewery operations, configuration B2

Both functions read only from <repo>/results/Aggregated and from the model package <repo>/model/src.
Axes are placed in pixel coordinates of the 600-dpi canvas so that the layout is reproducible.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.lines import Line2D                               # noqa: E402
from matplotlib.patches import Patch                              # noqa: E402
from matplotlib.ticker import FuncFormatter, FixedLocator         # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import figstyle                                                    # noqa: E402
from figstyle import ORANGE, BLUE, NAVY, GREY, LBLUE              # noqa: E402

LGREY = "#C9C9C9"      # filling / utilities
DGREY = "#4D4D4D"      # brewhouse rinse
BANDG = "#EFEFEF"      # Sundays without cellar staff
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "Mon"]
DPI = 600
TICK_C = "#4D4D4D"


# ----------------------------------------------------------------------------------------------------------------
def _style():
    figstyle.apply()
    plt.rcParams.update({
        "font.size": 7, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.minor.width": 0.7, "ytick.minor.width": 0.7,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "xtick.major.pad": 3.5, "ytick.major.pad": 3.5, "axes.labelpad": 4.0,
        "lines.solid_capstyle": "round", "lines.dash_capstyle": "butt",
        "mathtext.fontset": "dejavusans",          # as in the original figures (long minus sign of the exponents)
        "xtick.labelcolor": "#4D4D4D", "ytick.labelcolor": "#4D4D4D", "legend.labelcolor": "black",
    })


def _canvas(w_px, h_px):
    return plt.figure(figsize=(w_px / DPI, h_px / DPI), dpi=DPI)


def _axes_px(fig, w_px, h_px, left, top, right, bottom):
    """Axes whose frame lies at the given pixel coordinates (origin top-left)."""
    return fig.add_axes([left / w_px, 1.0 - bottom / h_px, (right - left) / w_px, (bottom - top) / h_px])


def _letter(fig, w_px, h_px, x_px, base_px, s):
    fig.text(x_px / w_px, 1.0 - base_px / h_px, s, fontsize=LETTER_PT, fontweight="bold", ha="left", va="baseline",
             color="black")


LETTER_PT = 9.0


def _legend(ax, handles, labels, **kw):
    args = dict(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.5, frameon=False, fontsize=7)
    args.update(kw)
    return ax.legend(handles, labels, **args)


# ----------------------------------------------------------------------------------------------------------------
def fig3(repo, out_png):
    sys.path.insert(0, os.path.join(repo, "model", "src"))
    from sbrew import simulate
    from sbrew.equalization import linear_reservoir
    from sbrew.profiles import bin_rect
    from sbrew.events import AREA, TYPES

    _style()
    agg = os.path.join(repo, "results", "Aggregated")
    ser = pd.read_csv(os.path.join(agg, "representative_series_B2.csv"))
    ev = pd.read_csv(os.path.join(agg, "representative_events_B2.csv"))
    dt = float(ser["t_h"].iloc[1] - ser["t_h"].iloc[0])             # 0.25 h
    n = len(ser)
    lo, hi = 168.0, 336.0                                           # second week of the window (Mon-Mon)
    i0, i1 = int(round(lo / dt)), int(round(hi / dt))
    sl = slice(i0, i1 + 1)
    t = ser["t_h"].values[sl]

    # (a) flow in m3/h ----------------------------------------------------------------------------------------
    q0 = ser["Q_S0_m3"].values
    flow0 = q0 / dt
    flow_m2 = linear_reservoir(q0, 2.25, dt) / dt                   # mid-range tau of structure M2
    flow9 = ser["Q_S9_m3"].values / dt

    # (b) COD load by area (kg/h) ------------------------------------------------------------------------------
    names = np.array(TYPES)[ev["typ"].astype(int).values]
    areas = np.array([AREA[x] for x in names])
    order = ["utilities", "packaging", "cellar", "brewhouse", "fermentation"]
    load = {}
    for a in order:
        m = areas == a
        load[a] = bin_rect(ev["t0"].values[m], ev["dur"].values[m], ev["M"].values[m], n, dt) / dt
    tot = sum(load.values())
    l0 = ser["L_S0_kg"].values / dt
    if not np.allclose(tot, l0, rtol=1e-6, atol=1e-6):
        print("WARNING fig3: area loads do not add up to the S0 series (max abs diff %.3g kg/h)" % np.abs(tot - l0).max())
    per_day = int(round(24.0 / dt))
    d0, d1 = int(lo // 24), int(hi // 24)
    daily = np.array([l0[d * per_day:(d + 1) * per_day].mean() for d in range(d0, d1)])
    c_thr = 2.0 * simulate.nominal_design("B2", "M0")["L_kgh"]       # family C: kappa = 2 x nominal design mean load

    # (c) COD concentration, mg/L -------------------------------------------------------------------------------
    def conc(s):
        q = ser[f"Q_{s}_m3"].values
        l = ser[f"L_{s}_kg"].values
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(q > 0, 1000.0 * l / q, np.nan)

    W, H = 4172, 3591
    fig = _canvas(W, H)
    L_, R_ = 321.0, 3259.0
    rows = [(167.0, 1029.0), (1356.0, 2218.0), (2545.0, 3407.0)]
    axa, axb, axc = [_axes_px(fig, W, H, L_, tp, R_, bt) for tp, bt in rows]

    la = dict(solid_capstyle="round")
    axa.plot(t, flow0[sl], color=LBLUE, lw=0.8, label="S0 at area outlets", **la)
    axa.plot(t, flow_m2[sl], color=NAVY, lw=1.2, label="S0 after collection (M2)", **la)
    axa.plot(t, flow9[sl], color=ORANGE, lw=1.4, label="S9 equalised", **la)
    axa.set_ylabel("Flow (m$^3$ h$^{-1}$)")
    _legend(axa, *axa.get_legend_handles_labels(), handlelength=1.6)

    cols = dict(utilities=LGREY, packaging=GREY, cellar=LBLUE, brewhouse=NAVY, fermentation=ORANGE)
    bottom = np.zeros(i1 - i0)
    for a in order:
        v = load[a][i0:i1]
        axb.bar(t[:-1], v, width=dt, bottom=bottom, align="edge", color=cols[a], linewidth=0, label=a)
        bottom = bottom + v
    axb.stairs(daily, np.arange(lo, hi + 1, 24.0), color="black", lw=1.1, baseline=None, label="daily mean")
    axb.axhline(c_thr, color=TICK_C, lw=1.0, ls=":", label="threshold C (\u03ba = 2)")
    axb.set_ylabel("COD load (kg h$^{-1}$)")
    h, lab = axb.get_legend_handles_labels()
    keep = [lab.index(x) for x in order + ["daily mean", "threshold C (\u03ba = 2)"]]
    _legend(axb, [h[k] for k in keep], [lab[k] for k in keep], handlelength=1.6)

    axc.plot(t, conc("S0")[sl], color=BLUE, lw=0.8, label="S0 baseline", **la)
    axc.plot(t, conc("S3")[sl], color=ORANGE, lw=1.0, label="S3 water \u221230%", **la)
    axc.plot(t, conc("S9")[sl], color=NAVY, lw=1.2, ls=(0, (4.3, 2.4)), label="S9 equalised", **la)
    axc.set_yscale("log")
    axc.set_ylabel("COD (mg L$^{-1}$)")
    _legend(axc, *axc.get_legend_handles_labels(), handlelength=1.6)

    for ax in (axa, axb, axc):
        ax.set_xlim(lo, hi)
        ax.set_xticks(np.arange(lo, hi + 1, 24.0))
        ax.spines["left"].set_color(TICK_C); ax.spines["bottom"].set_color(TICK_C)
        ax.tick_params(which="both", color=TICK_C)
    axa.set_xticklabels([]); axb.set_xticklabels([])
    axc.set_xticklabels(DAYS)

    for (tp, bt), s in zip(rows, "abc"):
        _letter(fig, W, H, LET_X3, tp - LET_DY3, s)
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)


LET_X3, LET_DY3 = 86.0, 37.0


# ----------------------------------------------------------------------------------------------------------------
def figS2(repo, out_png):
    sys.path.insert(0, os.path.join(repo, "model", "src"))
    from sbrew.events import AREA, TYPES

    _style()
    agg = os.path.join(repo, "results", "Aggregated")
    ev = pd.read_csv(os.path.join(agg, "representative_events_B2.csv"))
    cy = pd.read_csv(os.path.join(agg, "representative_cycles_B2.csv"))
    warm = 672.0                                                   # 28-day warm-up (h)
    ndays = 35

    W, H = 4152, 3021
    fig = _canvas(W, H)
    L_, R_ = 318.0, 3212.0
    axa = _axes_px(fig, W, H, L_, 176.0, R_, 1406.0)
    axb = _axes_px(fig, W, H, L_, 1851.0, R_, 2837.0)

    # (a) fermenter occupancy ----------------------------------------------------------------------------------
    for d in range(6, ndays, 7):                                    # Sundays (window starts on Monday)
        axa.axvspan(d, d + 1, color=BANDG, lw=0, zorder=0)
    c = cy.copy()
    for k in ["t_first_cast", "t_full", "t_yeast1", "t_yeast2", "t_transfer", "t_cip", "t_free"]:
        c[k] = (c[k] - warm) / 24.0
    c = c[(c["t_free"] > 0) & (c["t_first_cast"] < ndays)]
    hbar = 0.66
    segs = [("t_first_cast", "t_full", LGREY), ("t_full", "t_yeast1", LBLUE), ("t_yeast1", "t_transfer", BLUE),
            ("t_transfer", "t_free", ORANGE)]
    for a, b, col in segs:
        axa.barh(c["tank"].values + 1, c[b].values - c[a].values, left=c[a].values, height=hbar, color=col,
                 linewidth=0, zorder=2)
    for k in ("t_yeast1", "t_yeast2"):
        m = (c[k] >= 0) & (c[k] <= ndays)
        axa.plot(c.loc[m, k], c.loc[m, "tank"] + 1, ls="none", marker="v", ms=TRI_MS, mfc="white", mec=NAVY,
                 mew=TRI_MEW, zorder=4)
    axa.set_xlim(0, ndays); axa.set_ylim(0, 15)
    axa.set_xticks(range(0, ndays + 1, 5)); axa.set_yticks(range(0, 15, 2))
    axa.set_xlabel("Day of analysis window"); axa.set_ylabel("Fermenter")
    ha = [Patch(fc=LGREY, ec=LGREY, lw=0.5), Patch(fc=LBLUE, ec=LBLUE, lw=0.5), Patch(fc=BLUE, ec=BLUE, lw=0.5),
          Patch(fc=ORANGE, ec=ORANGE, lw=0.5),
          Line2D([], [], ls="none", marker="v", ms=6.2, mfc="white", mec=NAVY, mew=0.9),
          Patch(fc=BANDG, ec=BANDG, lw=0.5)]
    _legend(axa, ha, ["Filling", "Primary fermentation", "Maturation", "Transfer and CIP", "Yeast cropping",
                      "Sunday (no cellar shift)"])

    # (b) COD mass per event, first week -------------------------------------------------------------------------
    names = np.array(TYPES)[ev["typ"].astype(int).values]
    e = ev.assign(name=names, area=[AREA[x] for x in names])
    e = e[(e["t0"] >= 0) & (e["t0"] < 168.0) & (e["M"] > 0)]
    style = {                                         # name: (colour, marker, ms, mew, filled)
        "wort_loss": (NAVY, "o", 4.3, 0.5, True), "bh_rinse": (DGREY, "o", 4.3, 0.5, True),
        "yeast1": (ORANGE, "v", 4.7, 0.5, True), "yeast2": (ORANGE, "v", 4.7, 0.5, True),
        "transfer": (ORANGE, "s", 4.3, 0.5, True), "cip_ferm": (ORANGE, "D", 3.6, 1.0, False),
        "cip_bbt": (BLUE, "^", 4.7, 0.5, True), "packaging": (GREY, "P", 4.3, 0.5, True),
        "utility": (LGREY, "o", 2.6, 0.5, True)}
    for nm, (col, mk, ms, mew, filled) in style.items():
        s = e[e["name"] == nm]
        if not len(s):
            continue
        axb.vlines(s["t0"], 0.1, s["M"], color=col, alpha=0.6, lw=0.65, zorder=2)
        axb.plot(s["t0"], s["M"], ls="none", marker=mk, ms=ms, mfc=col if filled else "white", mec=col, mew=mew,
                 zorder=3)
    axb.set_yscale("log"); axb.set_ylim(0.1, 3000); axb.set_xlim(0, 168)
    axb.set_xticks(np.arange(0, 169, 24)); axb.set_xticklabels(DAYS)
    axb.yaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100, 1000]))
    axb.yaxis.set_major_formatter(FuncFormatter(lambda v, p: {0.1: "0.1", 1: "1", 10: "10", 100: "100",
                                                              1000: "1k"}.get(round(v, 3), "")))
    axb.set_ylabel("COD per event (kg)")
    lab = [("wort/trub loss", "wort_loss"), ("brewhouse rinse", "bh_rinse"), ("yeast discharge", "yeast1"),
           ("transfer loss", "transfer"), ("fermenter CIP", "cip_ferm"), ("BBT CIP", "cip_bbt"),
           ("packaging (shift block)", "packaging"), ("utilities (daily block)", "utility")]
    hb = []
    for _, nm in lab:
        col, mk, ms, mew, filled = style[nm]
        hb.append(Line2D([], [], ls="none", marker=mk, ms=ms, mfc=col if filled else "white", mec=col, mew=mew))
    _legend(axb, hb, [x for x, _ in lab])

    for ax in (axa, axb):
        ax.spines["left"].set_color(TICK_C); ax.spines["bottom"].set_color(TICK_C)
        ax.tick_params(which="both", color=TICK_C)
    _letter(fig, W, H, LET_XS2[0], LET_BS2[0], "a")
    _letter(fig, W, H, LET_XS2[1], LET_BS2[1], "b")
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)


TRI_MS, TRI_MEW = 3.7, 0.55
LET_XS2, LET_BS2 = (115.0, 115.0), (130.0, 1812.0)
