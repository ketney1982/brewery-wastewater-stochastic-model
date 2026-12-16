# Author: Ketney Otto
"""Figure 5 and Figure 6 of the brewery-wastewater study, redrawn from the statistical results tables.

    fig5(repo, out_png)   Figure 5 - treatment-capacity exceedance and temporal masking
                          (a) results/Statistical/exceedance_curves.csv    (scenario S0, families A/B/C, B1-B3)
                          (b) results/Statistical/masking_surface.csv      (B2, S0, family C, kappa 1.25-3,
                                                                            mean and 2.5-97.5 percentile band over epistemic draws)
                          (c) results/Statistical/exceedance_curves.csv    (family C, kappa 2: mean TCEP_day of each
                                                                            scenario minus that of S0, percentage points)
    fig6(repo, out_png)   Figure 6 - structural uncertainty
                          (a) results/Statistical/structural_effects.csv     (B2, kind 'rel', structure effect / M0 effect)
                          (b) results/Statistical/structural_attribution.csv (Lshare_all_fermentation, Lshare_p95_fermentation)
                          (c) results/Statistical/structural_decisions.csv   (P_all_three, S7/S10/S11, B1-B3)

Both functions read only from <repo>/results/Statistical; extra columns in the tables are ignored.
Axes are placed in pixel coordinates of the 600-dpi canvas so that the layout is reproducible
(Figure 5: 4344 x 3585 px, Figure 6: 4395 x 3592 px).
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
from matplotlib.ticker import FuncFormatter, FixedLocator, MaxNLocator, NullFormatter, LogLocator   # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import figstyle                                                    # noqa: E402
from figstyle import ORANGE, BLUE, NAVY, GREY, LBLUE, BAND         # noqa: E402

DPI = 600
TICK_C = "#444444"
LGREY = "#C9C9C9"
DGREY = "#4D4D4D"
STRIPE = "#EFEFEF"
LETTER_PT = 9.0
CFG = ("B1", "B2", "B3")
CFG_COL = {"B1": LBLUE, "B2": BLUE, "B3": NAVY}
MINUS = "\u2212"


# ----------------------------------------------------------------------------------------------------------------
def _style():
    figstyle.apply()
    plt.rcParams.update({
        "font.size": 7, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "xtick.major.pad": 3.5, "ytick.major.pad": 3.5, "axes.labelpad": 4.0,
        "lines.solid_capstyle": "butt", "lines.dash_capstyle": "butt",
    })


def _canvas(w_px, h_px):
    return plt.figure(figsize=(w_px / DPI, h_px / DPI), dpi=DPI)


def _axes_px(fig, w_px, h_px, left, top, right, bottom):
    """Axes whose frame lies at the given pixel coordinates (origin top-left)."""
    return fig.add_axes([left / w_px, 1.0 - bottom / h_px, (right - left) / w_px, (bottom - top) / h_px])


def _letter(fig, w_px, h_px, x_px, base_px, s):
    fig.text(x_px / w_px, 1.0 - base_px / h_px, s, fontsize=LETTER_PT, fontweight="bold", ha="left", va="baseline")


def _frame(ax):
    for k in ("left", "bottom"):
        ax.spines[k].set_color(TICK_C)
    ax.tick_params(which="both", color=TICK_C)


def _read(repo, name):
    return pd.read_csv(os.path.join(repo, "results", "Statistical", name))


# ================================================================================================================
# Figure 5
# ================================================================================================================
F5_W, F5_H = 4344, 3585
F5_LET = {"a": (574.0, 129.0), "b": (2446.0, 129.0), "c": (59.0, 1843.0)}      # glyph-left x, baseline y (px)
F5_SCEN = [("S3", "S3 water \u221230%"), ("S6", "S6 yeast 90%"), ("S7", "S7 beer loss \u221225%"),
           ("S8", "S8 holding tank"), ("S9", "S9 equalisation"), ("S10", "S10 integrated prevention"),
           ("S11", "S11 integrated management")]


def fig5(repo, out_png):
    _style()
    exc = _read(repo, "exceedance_curves.csv")
    msk = _read(repo, "masking_surface.csv")
    W, H = F5_W, F5_H
    fig = _canvas(W, H)
    axa = _axes_px(fig, W, H, 958.0, 170.0, 2237.2, 1228.0)
    axb = _axes_px(fig, W, H, 2814.0, 170.0, 4285.0, 1228.0)
    axc = _axes_px(fig, W, H, 958.0, 1884.0, 4285.0, 2942.2)

    # ---- (a) share of days with >= 1 15-min exceedance vs kappa --------------------------------------------------
    base = exc[exc["scenario"] == "S0"]
    mk = {"B1": "o", "B2": "s", "B3": "^"}
    ls = {"A": "-", "B": "--", "C": ":"}
    allv = []
    for cfg in CFG:
        for fam in ("C", "B", "A"):                                  # solid line (family A) drawn on top
            d = base[(base["config"] == cfg) & (base["family"] == fam)].sort_values("kappa")
            if not len(d):
                continue
            allv.extend(d["TCEP_day"].tolist())
            axa.plot(d["kappa"], d["TCEP_day"], color=CFG_COL[cfg], ls=ls[fam], lw=1.0, marker=mk[cfg],
                     ms={"B1": 4.0, "B2": 4.1, "B3": 4.5}[cfg], mew=0, zorder=3 if fam == "A" else 2)
    allv = np.array(allv)
    lo, hi = allv.min(), allv.max()
    axa.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
    kap = sorted(base["kappa"].unique())
    axa.set_xlim(min(kap) - 0.05 * (max(kap) - min(kap)), max(kap) + 0.05 * (max(kap) - min(kap)))
    axa.set_xticks([1.25, 2.0, 3.0])
    axa.set_xticklabels(["1.25", "2", "3"])
    axa.yaxis.set_major_locator(MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10]))
    axa.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%.2f" % v))
    axa.set_xlabel("Threshold \u03ba (\u00d7 reference mean load)")
    axa.set_ylabel("Days with \u2265 1 15-min exceedance")

    # ---- (b) masking surface, B2, S0, family C ------------------------------------------------------------------
    s = msk[(msk["config"] == "B2") & (msk["scenario"] == "S0") & (msk["family"] == "C")]
    kcol = {1.25: LGREY, 1.5: GREY, 2.0: ORANGE, 2.5: DGREY, 3.0: "black"}
    kw = {1.25: (1.0, 3.1), 1.5: (1.0, 3.1), 2.0: (1.8, 4.1), 2.5: (1.0, 3.1), 3.0: (1.0, 3.1)}
    hl = s[np.isclose(s["kappa"], 2.0)].sort_values("monitor_h")
    axb.fill_between(hl["monitor_h"], hl["P2_5"], hl["P97_5"], color=ORANGE, alpha=0.22, lw=0, zorder=1)
    ends = {}
    for k in (1.25, 1.5, 2.5, 3.0, 2.0):                             # highlighted kappa drawn last
        d = s[np.isclose(s["kappa"], k)].sort_values("monitor_h")
        if not len(d):
            continue
        lw, ms = kw[k]
        axb.plot(d["monitor_h"], d["mean"], color=kcol[k], lw=lw, marker="o", ms=ms, mew=0,
                 zorder=4 if k == 2.0 else 3)
        ends[k] = float(d["mean"].iloc[-1])
    # kappa labels at the right-hand end, pushed apart where they would collide
    ypos, prev = {}, None
    for k in sorted(ends, key=lambda q: ends[q]):
        y = ends[k] if prev is None else max(ends[k], prev + 0.0784)
        ypos[k], prev = y, y
    xr = float(s["monitor_h"].max())
    for k, y in ypos.items():
        txt = "\u03ba = %g" % k
        axb.annotate(txt, xy=(xr, y), xytext=(4.2, 0.0), textcoords="offset points", ha="left", va="center",
                     fontsize=7, color=ORANGE if k == 2.0 else TICK_C, fontweight="bold" if k == 2.0 else "normal",
                     annotation_clip=False)
    axb.set_xscale("log")
    axb.set_xlim(0.4, 58.0)
    axb.set_ylim(0.0, 1.0)
    axb.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4, 8, 24]))
    axb.xaxis.set_major_formatter(FuncFormatter(lambda v, p: "%g" % v))
    axb.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=12))
    axb.xaxis.set_minor_formatter(NullFormatter())
    axb.set_yticks(np.arange(0, 1.01, 0.2))
    axb.yaxis.set_major_formatter(FuncFormatter(lambda v, p: "%.1f" % v))
    axb.set_xlabel("Monitoring interval (h)")
    axb.set_ylabel("Share of days with a masked exceedance")

    # ---- (c) change of the share of days with an exceedance of threshold C (kappa = 2), vs S0 -----------------------
    c = exc[(exc["family"] == "C") & np.isclose(exc["kappa"], 2.0)]
    piv = c.pivot(index="scenario", columns="config", values="TCEP_day")
    diff = (piv.sub(piv.loc["S0"], axis=1) * 100.0)
    rows = [(sc, lab) for sc, lab in F5_SCEN]
    n = len(rows)
    for i in range(0, n, 2):
        axc.axhspan(i - 0.46, i + 0.46, color=STRIPE, lw=0, zorder=0)
    axc.axvline(0, color=GREY, lw=0.6, zorder=3)
    h = 0.27
    for i, (sc, lab) in enumerate(rows):
        vals = [float(diff.loc[sc, cfg]) if (sc in diff.index and cfg in diff.columns) else 0.0 for cfg in CFG]
        for j, cfg in enumerate(CFG):
            v = vals[j]
            axc.barh(i + (j - 1) * h, v, height=h, color=CFG_COL[cfg], edgecolor="white", linewidth=0.3, zorder=2)
            if abs(v) >= 10.0:
                axc.annotate("%d" % round(v) if v >= 0 else MINUS + "%d" % abs(round(v)),
                             xy=(v, i + (j - 1) * h), xytext=(-3.86 if v < 0 else 3.86, 0), textcoords="offset points",
                             ha="right" if v < 0 else "left", va="center", fontsize=7, color=TICK_C, zorder=5)
        if max(abs(x) for x in vals) < 0.5:
            axc.text(-1.2, i, "no change", ha="right", va="center", fontsize=7, color=GREY, style="italic", zorder=4)
    axc.set_ylim(n - 1 + 0.6, -0.6)
    axc.set_xlim(-60, 3.0)
    axc.set_yticks(range(n))
    axc.set_yticklabels([lab for _, lab in rows])
    axc.tick_params(axis="y", length=0)
    axc.set_xticks(np.arange(-60, 1, 10))
    axc.set_xlabel("Change in the share of days with a 15-min exceedance of threshold C (\u03ba = 2) vs S0 "
                   "(percentage points)")

    for ax in (axa, axb, axc):
        _frame(ax)

    # ---- legend ---------------------------------------------------------------------------------------------------
    hs = [Line2D([], [], ls="none", marker="o", ms=5.7, mfc=LBLUE, mec="none"),
          Line2D([], [], ls="none", marker="s", ms=5.4, mfc=BLUE, mec="none"),
          Line2D([], [], ls="none", marker="^", ms=5.8, mfc=NAVY, mec="none"),
          Line2D([], [], color=DGREY, lw=1.0, ls="-"),
          Line2D([], [], color=DGREY, lw=1.0, ls="--"),
          Line2D([], [], color=DGREY, lw=1.0, ls=":")]
    lb = ["B1", "B2", "B3", "A: per trajectory", "B: per epistemic draw", "C: fixed nominal"]
    fig.legend(hs, lb, loc="center", bbox_to_anchor=(2254.0 / W, 1.0 - 3466.5 / H), ncol=6, frameon=False, fontsize=7,
               handlelength=2.1, handletextpad=0.733, columnspacing=1.97, borderpad=0.4)

    for k, (x, b) in F5_LET.items():
        _letter(fig, W, H, x, b, k)
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)


# ================================================================================================================
# Figure 6
# ================================================================================================================
F6_W, F6_H = 4395, 3592
F6_LET = {"a": (235.0, 130.0), "b": (60.0, 1915.0), "c": (2294.0, 1915.0)}
F6_ROWS = [("S3", "FWCOD", "S3 water \u221230%: FWCOD"),
           ("S6", "SCL", "S6 yeast 90%: SCL"),
           ("S7", "SCL", "S7 beer loss \u221225%: SCL"),
           ("S10", "SCL", "S10 integrated prevention: SCL"),
           ("S9", "TPAF15", "S9 equalisation: TPAF$_{15}$"),
           ("S9", "C_EOL_k2.0", "S9 equalisation: EOL$_C$"),
           ("S11", "C_EOL_k2.0", "S11 integrated management: EOL$_C$")]
F6_M0_PT = 7.0
F6_MARK = [("M1", "s", GREY, "M1 + unrepresented COD", -0.195), ("M2", "^", GREY, "M2 + collection attenuation", -0.065),
           ("M3", "D", GREY, "M3 + crew/CIP limits", 0.065), ("M4", "P", ORANGE, "M4 all three", 0.195)]


def fig6(repo, out_png):
    _style()
    eff = _read(repo, "structural_effects.csv")
    att = _read(repo, "structural_attribution.csv")
    dec = _read(repo, "structural_decisions.csv")
    W, H = F6_W, F6_H
    fig = _canvas(W, H)
    axa = _axes_px(fig, W, H, 1261.0, 198.0, 3314.0, 1413.0)
    axb = [_axes_px(fig, W, H, x, 2080.0, x + 526.5, 3295.0) for x in (387.0, 973.0, 1559.0)]
    axc = [_axes_px(fig, W, H, x, 2080.0, x + 527.0, 3295.0) for x in (2532.0, 3118.0, 3705.0)]

    # ---- (a) effect relative to M0, B2 ---------------------------------------------------------------------------
    e = eff[(eff["config"] == "B2") & (eff["kind"] == "rel")]

    def val(st, sc, ind, col):
        r = e[(e["structure"] == st) & (e["scenario"] == sc) & (e["indicator"] == ind)]
        return float(r[col].iloc[0])

    nrow = len(F6_ROWS)
    allx = []
    bands = []
    for i, (sc, ind, lab) in enumerate(F6_ROWS):
        m0 = val("M0", sc, ind, "median")
        if m0 == 0:
            bands.append(None)
            continue
        a, b = val("M0", sc, ind, "P2_5") / m0, val("M0", sc, ind, "P97_5") / m0
        bands.append((min(a, b), max(a, b)))
        allx.extend([a, b])
    for i, (sc, ind, lab) in enumerate(F6_ROWS):
        if bands[i] is not None:
            axa.barh(i, bands[i][1] - bands[i][0], left=bands[i][0], height=0.6, color=BAND, lw=0, zorder=1)
    axa.axvline(0, color=GREY, lw=0.8, zorder=1.5)
    axa.axvline(1.0, color=NAVY, lw=1.5, zorder=2)
    for key, mkr, col, _, off in F6_MARK:
        xs, ys = [], []
        for i, (sc, ind, lab) in enumerate(F6_ROWS):
            m0 = val("M0", sc, ind, "median")
            if m0 == 0:
                continue
            xs.append(val(key, sc, ind, "median") / m0)
            ys.append(i + off)
        allx.extend(xs)
        axa.plot(xs, ys, ls="none", marker=mkr, ms=5.5 if mkr == "P" else 4.7, mfc=col, mec="white", mew=0.6,
                 zorder=4)
    axa.text(1.0, -0.77, "M0", ha="center", va="center", fontsize=F6_M0_PT, fontweight="bold", color=NAVY, zorder=3)
    xmax = max(2.0, np.ceil((max(allx) + 0.05) / 0.05) * 0.05)
    axa.set_xlim(-0.05, xmax)
    axa.set_ylim(nrow - 1 + 0.599, -0.908)
    axa.set_yticks(range(nrow))
    axa.set_yticklabels([r[2] for r in F6_ROWS])
    axa.tick_params(axis="y", length=0)
    axa.set_xticks(np.arange(0, xmax + 1e-9, 0.25))
    axa.xaxis.set_major_formatter(FuncFormatter(lambda v, p: "%.2f" % v))
    axa.set_xlabel("Effect relative to the reference model M0 (1 = unchanged, 0 = no effect)")
    ha = [Line2D([], [], color=NAVY, lw=1.5)]
    for _, mkr, col, _, _ in F6_MARK:
        ha.append(Line2D([], [], ls="none", marker=mkr, ms=6.5 if mkr == "^" else 6.0, mfc=col, mec="none"))
    ha.append(Patch(fc=BAND, ec="none"))
    axa.legend(ha, ["M0 reference"] + [m[3] for m in F6_MARK] + ["95% interval of M0"], loc="center left",
               bbox_to_anchor=(3402.0 / W, 1.0 - 805.0 / H), bbox_transform=fig.transFigure, frameon=False,
               fontsize=7, handlelength=2.1, handletextpad=0.8, borderaxespad=0.0, borderpad=0.4)

    # ---- (b) fermentation share of COD ---------------------------------------------------------------------------
    structs = ["M0", "M1", "M2", "M3", "M4"]
    for j, cfg in enumerate(CFG):
        ax = axb[j]
        d = att[att["config"] == cfg].set_index("structure")
        xs = np.arange(len(structs))
        a = np.array([float(d.loc[s_, "Lshare_all_fermentation"]) for s_ in structs])
        p = np.array([float(d.loc[s_, "Lshare_p95_fermentation"]) for s_ in structs])
        ax.bar(xs, np.abs(p - a), bottom=np.minimum(a, p), width=0.5, color=ORANGE, alpha=0.35, lw=0, zorder=1)
        ax.plot(xs, a, ls="none", marker="o", ms=5.9, mfc=CFG_COL[cfg], mec="none", zorder=2)
        ax.plot(xs, p, ls="none", marker="o", ms=4.9, mfc="white", mec=ORANGE, mew=1.3, zorder=3)
        ax.set_xlim(-0.6, 4.6)
        ax.set_ylim(0, 1)
        ax.set_xticks(xs)
        ax.set_xticklabels(structs)
        ax.tick_params(axis="x", length=0)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        if j == 0:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p_: "%.1f" % v))
            ax.set_ylabel("Fermentation share of COD")
        else:
            ax.set_yticklabels([])
        ax.set_title(cfg, loc="left", fontsize=7.5, fontweight="bold", color=CFG_COL[cfg], pad=6.36)
        _frame(ax)
    hb = [Line2D([], [], ls="none", marker="o", ms=4.9, mfc="white", mec=ORANGE, mew=1.3),
          Line2D([], [], ls="none", marker="o", ms=5.9, mfc=DGREY, mec="none")]
    axb[0].legend(hb, ["peak intervals", "all load"], loc="upper left", bbox_to_anchor=(0.076, 0.995), frameon=False,
                  fontsize=7, handlelength=0.8, handletextpad=0.8, borderaxespad=0.0, borderpad=0.4)

    # ---- (c) probability that a scenario improves water, load and EOL at the same time ---------------------------------
    d = dec[dec["P_all_three"].notna() & dec["scenario"].isin(["S7", "S10", "S11"])]
    titles = {"S7": "S7 beer loss", "S10": "S10 prevention", "S11": "S11 management"}
    h = 0.27
    # panels only for scenarios with a non-zero probability under at least one structure and configuration
    scs = [s_ for s_ in ["S7", "S10", "S11"] if float(d[d["scenario"] == s_]["P_all_three"].max()) > 0]
    if len(scs) == 2:
        for a_ in axc:
            a_.remove()
        wpx = (4232.0 - 2532.0 - 59.0) / 2.0
        axc = [_axes_px(fig, W, H, 2532.0 + i_ * (wpx + 59.0), 2080.0, 2532.0 + i_ * (wpx + 59.0) + wpx, 3295.0)
               for i_ in range(2)]
    for k, sc in enumerate(scs):
        ax = axc[k]
        for i, st in enumerate(structs):
            for j, cfg in enumerate(CFG):
                r = d[(d["scenario"] == sc) & (d["structure"] == st) & (d["config"] == cfg)]
                v = float(r["P_all_three"].iloc[0]) if len(r) else 0.0
                ax.barh(i + (j - 1) * h, v, height=h, color=CFG_COL[cfg], edgecolor="white", linewidth=0.5, zorder=2)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(4.64, -0.64)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_yticks(range(5))
        if k == 0:
            ax.set_yticklabels(structs)
        else:
            ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        ax.set_title(titles[sc], loc="left", fontsize=7.5, fontweight="bold", color=NAVY, pad=6.36, x=-0.0038)
        _frame(ax)
    hc = [Patch(fc=CFG_COL[c_], ec="none") for c_ in CFG]
    if len(scs) == 3:
        axc[0].legend(hc, list(CFG), loc="lower left", bbox_to_anchor=(2825.0 / W, 1.0 - 3283.0 / H),
                      bbox_transform=fig.transFigure, frameon=False, fontsize=7, handlelength=1.1, handleheight=0.8,
                      handletextpad=0.8, borderaxespad=0.0, borderpad=0.4)
    else:  # no empty panel left for the legend: horizontal legend above the panels
        fig.legend(hc, list(CFG), loc="center", bbox_to_anchor=(3382.0 / W, 1.0 - 1840.0 / H), ncol=3, frameon=False,
                   fontsize=7, handlelength=1.1, handleheight=0.8, handletextpad=0.6, columnspacing=1.6,
                   borderaxespad=0.0, borderpad=0.2)
    fig.text(3378.0 / W, 1.0 - 3514.0 / H, "P(water, load and EOL$_C$ all improve)", fontsize=8, ha="center",
             va="baseline")

    for k, (x, b) in F6_LET.items():
        _letter(fig, W, H, x, b, k)
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)
