# Author: Ketney Otto
"""Figures S3, S4 and S5 of the brewery-wastewater study, drawn from the statistical results of the repository.

    figS3(repo, out_png)  Figure S3 - median paired change of eight indicators in B1-B3 for scenarios S1-S11
    figS4(repo, out_png)  Figure S4 - (a) Morris screening of B2, (b) epistemic share of variance
    figS5(repo, out_png)  Figure S5 - robustness of key effects to modelling assumptions (B2)

All functions read only from <repo>/results/Statistical and <repo>/results/Sensitivity. Axes are placed in pixel
coordinates of the 600-dpi canvas, so that the layout of the three figures is reproducible.

Columns used
    results/Statistical/paired_differences.csv   config, scenario, indicator, median_diff, P2_5, P97_5,
                                                 median_rel, rel_P2_5, rel_P97_5
    results/Statistical/variance_decomposition.csv  config, quantity, share_epistemic, share_epistemic_P2_5,
                                                 share_epistemic_P97_5
    results/Statistical/robustness.csv           tag, config, scenario, indicator, kind, median, P2_5, P97_5
    results/Sensitivity/morris_B2.csv            output, parameter, mu_star
"""
import contextlib
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.lines import Line2D                               # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import figstyle                                                    # noqa: E402
from figstyle import ORANGE, BLUE, NAVY, GREY, LBLUE              # noqa: E402

LGREY = "#C9C9C9"
BANDG = "#EFEFEF"
TICK_C = "#4D4D4D"
DPI = 600
LETTER_PT = 9.0
TITLE_PT = 7.5
CONFIGS = ("B1", "B2", "B3")
CFG_COL = {"B1": LBLUE, "B2": BLUE, "B3": NAVY}
CFG_MK = {"B1": ("o", 4.5), "B2": ("s", 4.5), "B3": ("^", 5.1)}
CFG_OFF = {"B1": -0.217, "B2": 0.0, "B3": 0.217}                      # row offsets (axis is inverted: B1 above B3)
MINUS = "\u2212"


# ----------------------------------------------------------------------------------------------------------------
def _style():
    figstyle.apply()
    plt.rcParams.update({
        "font.size": 7, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "axes.edgecolor": TICK_C, "xtick.color": TICK_C, "ytick.color": TICK_C,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0,
        "xtick.major.pad": 3.5, "ytick.major.pad": 3.5, "axes.labelpad": 4.0,
        "lines.solid_capstyle": "butt", "lines.dash_capstyle": "butt",
    })


@contextlib.contextmanager
def _mathtext_shrink(factor=0.75):
    """Sub- and superscripts of the labels are set at 0.75 of the text size (matplotlib default 0.7)."""
    import matplotlib._mathtext as mt
    old = mt.SHRINK_FACTOR
    mt.SHRINK_FACTOR = factor
    try:
        yield
    finally:
        mt.SHRINK_FACTOR = old


def _canvas(w_px, h_px):
    return plt.figure(figsize=(w_px / DPI, h_px / DPI), dpi=DPI)


def _axes_px(fig, w_px, h_px, left, top, right, bottom):
    """Axes whose frame lies at the given pixel coordinates (origin top-left)."""
    return fig.add_axes([left / w_px, 1.0 - bottom / h_px, (right - left) / w_px, (bottom - top) / h_px])


def _text_px(fig, w_px, h_px, x_px, base_px, s, **kw):
    return fig.text(x_px / w_px, 1.0 - base_px / h_px, s, va="baseline", ha=kw.pop("ha", "left"), **kw)


def _letter(fig, w_px, h_px, x_px, base_px, s):
    _text_px(fig, w_px, h_px, x_px, base_px, s, fontsize=LETTER_PT, fontweight="bold", color="black")


def _title(fig, w_px, h_px, x_px, base_px, s):
    _text_px(fig, w_px, h_px, x_px, base_px, s, fontsize=TITLE_PT, fontweight="bold", color=NAVY)


def _frame(ax):
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(TICK_C)
    ax.tick_params(which="both", color=TICK_C)


LEG_MS = {"B1": 5.5, "B2": 5.5, "B3": 6.3}


def _cfg_legend(fig, w_px, h_px, x_px, ymid_px):
    hs = [Line2D([], [], ls="none", marker=CFG_MK[c][0], ms=LEG_MS[c], mfc=CFG_COL[c], mec=CFG_COL[c], mew=0)
          for c in CONFIGS]
    return fig.legend(hs, list(CONFIGS), loc="center left", ncol=3, frameon=False, fontsize=7, borderaxespad=0.0,
                      bbox_to_anchor=(x_px / w_px, 1.0 - ymid_px / h_px), labelcolor="black")


def _pad_lim(lo, hi, frac):
    span = hi - lo
    if span <= 0:
        span = max(abs(hi), 1e-9)
    return lo - frac * span, hi + frac * span


# ----------------------------------------------------------------------------------------------------------------
# Figure S3
# ----------------------------------------------------------------------------------------------------------------
S3_SCEN = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11"]
S3_LAB = ["S1 water \u221210%", "S2 water \u221220%", "S3 water \u221230%", "S4 CIP reuse", "S5 yeast 50%",
          "S6 yeast 90%", "S7 beer loss \u221225%", "S8 scheduling", "S9 equalisation", "S10 integrated prevention",
          "S11 integrated management"]
# (indicator, title, kind, x-label); kind 'rel' = median_rel x 100 (per cent), 'pp' = median_diff x 100 (percentage points)
S3_PANELS = [
    ("beer_hL", "Packaged beer", "rel"), ("SFWC", "SFWC", "rel"), ("SCL", "SCL", "rel"), ("FWCOD", "FWCOD", "rel"),
    ("TPAF15", "TPAF$_{15}$", "rel"), ("C_EOL_k2.0", "EOL$_{C}$", "rel"),
    ("C_TCEP_day_k2.0", "TCEP$_{C}$", "pp"), ("TRMI_k2.0", "TRMI", "pp"),
]


def figS3(repo, out_png):
    d = pd.read_csv(os.path.join(repo, "results", "Statistical", "paired_differences.csv"))
    _style()
    W, H = 4246, 3855
    fig = _canvas(W, H)
    lefts = [817.0, 1683.0, 2548.0, 3414.0]
    wid = 773.5
    rows = [(176.0, 1525.0), (2091.0, 3440.0)]
    n = len(S3_SCEN)
    for ip, (ind, ttl, kind) in enumerate(S3_PANELS):
        r, c = divmod(ip, 4)
        top, bot = rows[r]
        ax = _axes_px(fig, W, H, lefts[c], top, lefts[c] + wid, bot)
        sub = d[d["indicator"] == ind]
        ax.axvline(0.0, color=GREY, lw=0.6, zorder=1)
        for i in (9, 10):                                          # integrated scenarios
            ax.axhspan(i - 0.45, i + 0.45, facecolor=ORANGE, alpha=0.125, lw=0, zorder=0)
        xs_all = []
        for cfg in CONFIGS:
            s = sub[sub["config"] == cfg].set_index("scenario").reindex(S3_SCEN)
            if kind == "rel":
                m, lo, hi = 100 * s["median_rel"], 100 * s["rel_P2_5"], 100 * s["rel_P97_5"]
            else:
                m, lo, hi = 100 * s["median_diff"], 100 * s["P2_5"], 100 * s["P97_5"]
            y = np.arange(n) + CFG_OFF[cfg]
            for yy, a_, b_ in zip(y, lo.values, hi.values):
                ax.plot([a_, b_], [yy, yy], color=CFG_COL[cfg], alpha=0.6, lw=0.7, solid_capstyle="projecting",
                        zorder=2)
            mk, ms = CFG_MK[cfg]
            ax.plot(m.values, y, ls="none", marker=mk, ms=ms, mfc=CFG_COL[cfg], mec=CFG_COL[cfg], mew=0, zorder=3)
            xs_all += [np.nanmin(lo.values), np.nanmax(hi.values)]
        lo_, hi_ = min(np.nanmin(xs_all), 0.0), max(np.nanmax(xs_all), 0.0)      # the zero line is part of the data
        ax.set_xlim(*_pad_lim(lo_, hi_, 0.05))
        ax.set_ylim(10.98, -0.75)
        ax.set_yticks(range(n))
        if c == 0:
            ax.set_yticklabels(S3_LAB)
        else:
            ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Change vs S0 (%)" if kind == "rel" else "Change vs S0 (p.p.)")
        _frame(ax)
        _letter(fig, W, H, 739.5 + (lefts[c] - lefts[0]), 129.5 + (top - rows[0][0]), "abcdefgh"[ip])
        _title(fig, W, H, lefts[c], 118.5 + (top - rows[0][0]), ttl)
    _cfg_legend(fig, W, H, 1851.5, 3734.0)
    with _mathtext_shrink():
        fig.savefig(out_png, dpi=DPI)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------
# Figure S4
# ----------------------------------------------------------------------------------------------------------------
PARAM_LAB = {
    "ABV_pct": "Beer alcohol content", "real_extract_pct": "Beer real extract", "k_extract": "COD of extract",
    "plato_wort": "Wort original gravity", "slurry_kg_per_hL": "Yeast slurry per hL", "yeast_DM": "Slurry dry matter",
    "k_COD_yeast": "COD of yeast dry matter", "cell_water": "Intracellular water", "f_drain": "Yeast fraction to drain",
    "transfer_loss": "Transfer/filtration loss", "wort_loss": "Wort/trub loss", "pack_loss": "Packaging loss",
    "cip_water_ratio": "CIP water per tank volume", "cip_film": "Residual product film",
    "bh_water": "Brewhouse rinse water", "filt_water": "Filtration flushing water", "pack_water": "Packaging water",
    "util_water": "Utility water", "util_COD_mgL": "Utility COD", "evap_frac": "Wort evaporation",
    "grain_water": "Water in spent grain", "dur_scale": "Event duration multiplier",
}
S4_OUT = [("SFWC", "SFWC"), ("SCL", "SCL"), ("FWCOD", "FWCOD"), ("FPDI", "FPDI"),
          ("TPAF15", "TPAF$_{15}$"), ("TCEP_day_k2.0", "TCEP$_{day}$"),
          ("TRMI_k2.0", "TRMI"), ("WPDI_S2", "WPDI (S2)"),
          ("dTPAF15_S9", "\u0394TPAF$_{15}$ (S9)"), ("dSCL_S10", "\u0394SCL (S10)")]
S4_VAR = [("S0 SFWC", "SFWC"), ("S0 SCL", "SCL"), ("S0 FWCOD", "FWCOD"), ("S0 TPAF15", "TPAF$_{15}$"),
          ("S0 TCEP_day_k2.0", "TCEP$_{A}$"), ("S0 C_TCEP_day_k2.0", "TCEP$_{C}$"), ("S0 TRMI_k2.0", "TRMI"),
          ("S9-S0 TPAF15", "\u0394TPAF$_{15}$ (S9)"), ("S9-S0 TCEP_day_k2.0", "\u0394TCEP$_{A}$ (S9)")]
S4_MS = {"B1": ("o", 5.2), "B2": ("s", 5.2), "B3": ("^", 5.8)}
S4_OFF = {"B1": -0.24, "B2": 0.0, "B3": 0.24}


def figS4(repo, out_png):
    mor = pd.read_csv(os.path.join(repo, "results", "Sensitivity", "morris_B2.csv"))
    var = pd.read_csv(os.path.join(repo, "results", "Statistical", "variance_decomposition.csv"))
    _style()
    W, H = 4160, 5211
    fig = _canvas(W, H)
    topn = 4
    lefts = [1034.0, 3127.0]
    wid = 973.5
    tops = [220.0 + 673.0 * r for r in range(5)]
    hgt = 354.0
    for io, (out, ttl) in enumerate(S4_OUT):
        r, c = divmod(io, 2)
        ax = _axes_px(fig, W, H, lefts[c], tops[r], lefts[c] + wid, tops[r] + hgt)
        s = mor[mor["output"] == out].copy()
        s["n"] = s["mu_star"] / s["mu_star"].max()
        s = s.sort_values("mu_star", ascending=False).head(topn)
        for i, (par, v) in enumerate(zip(s["parameter"], s["n"])):
            col = ORANGE if i == 0 else LGREY
            ax.plot([0.0, v], [i, i], color=col, lw=1.4, solid_capstyle="butt", zorder=2)
            ax.plot([v], [i], ls="none", marker="o", ms=5.4, mfc=ORANGE if i == 0 else NAVY,
                    mec=ORANGE if i == 0 else NAVY, mew=0, zorder=3)
        ax.set_xlim(0.0, 1.08)
        ax.set_ylim(topn - 1 + 0.6, -0.6)
        ax.set_yticks(range(len(s)))
        ax.set_yticklabels([PARAM_LAB.get(p, p) for p in s["parameter"]])
        ax.tick_params(axis="y", length=0)
        ax.set_xticks([0.0, 0.5, 1.0])
        if r == 4:
            ax.set_xlabel("\u03bc* / largest \u03bc* of the output")
        _frame(ax)
        _title(fig, W, H, lefts[c], tops[r] - 28.5, ttl)
    _letter(fig, W, H, 60.0, 129.0, "a")

    # (b) epistemic share of variance
    axb = _axes_px(fig, W, H, 1034.0, 3947.0, 4100.0, 4761.0)
    n = len(S4_VAR)
    for i in range(1, n, 2):
        axb.axhspan(i - 0.45, i + 0.45, facecolor=BANDG, lw=0, zorder=0)
    for cfg in CONFIGS:
        sub = var[var["config"] == cfg].set_index("quantity").reindex([q for q, _ in S4_VAR])
        y = np.arange(n) + S4_OFF[cfg]
        for yy, a_, b_ in zip(y, sub["share_epistemic_P2_5"].values, sub["share_epistemic_P97_5"].values):
            axb.plot([a_, b_], [yy, yy], color=CFG_COL[cfg], lw=1.0, solid_capstyle="projecting", zorder=2)
        mk, ms = S4_MS[cfg]
        axb.plot(sub["share_epistemic"].values, y, ls="none", marker=mk, ms=ms, mfc=CFG_COL[cfg], mec=CFG_COL[cfg],
                 mew=0, zorder=3)
    axb.set_xlim(0.0, 1.02)
    axb.set_ylim(n - 1 + 0.67, -0.655)
    axb.set_yticks(range(n))
    axb.set_yticklabels([lab for _, lab in S4_VAR])
    axb.tick_params(axis="y", length=0)
    axb.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axb.set_xlabel("Epistemic share of variance")
    _frame(axb)
    _letter(fig, W, H, 513.0, 3902.0, "b")
    _cfg_legend(fig, W, H, 2089.0, 5090.0)
    with _mathtext_shrink():
        fig.savefig(out_png, dpi=DPI)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------
# Figure S5
# ----------------------------------------------------------------------------------------------------------------
S5_CASES = [("ref100", "Reference"), ("dt5", "Time step 5 min"), ("dt30", "Time step 30 min"),
            ("dt60", "Time step 60 min"), ("durprop", "Durations proportional to volume"),
            ("beta05", "CIP COD co-reduction 50%"), ("firstflush", "First-flush mass profile"),
            ("triangular", "Triangular priors"), ("comonotonic", "Comonotonic losses"),
            ("eq025", "Equalisation 0.25 d"), ("eq100", "Equalisation 1.0 d")]
# (scenario, indicator, title)
S5_PANELS = [("S2", "FWCOD", "S2: FWCOD"), ("S6", "SCL", "S6: SCL"), ("S7", "SCL", "S7: SCL"),
             ("S9", "TPAF60", "S9: TPAF$_{60}$"), ("S9", "EOL_k2.0", "S9: EOL"), ("S11", "EOL_k2.0", "S11: EOL")]


def figS5(repo, out_png):
    d = pd.read_csv(os.path.join(repo, "results", "Statistical", "robustness.csv"))
    d = d[(d["config"] == "B2") & (d["kind"] == "rel")]
    _style()
    W, H = 4146, 2114
    fig = _canvas(W, H)
    lefts = [977.0 + 531.8 * i for i in range(6)]
    wid, top, bot = 450.5, 311.0, 1781.0
    n = len(S5_CASES)
    for ip, (sc, ind, ttl) in enumerate(S5_PANELS):
        ax = _axes_px(fig, W, H, lefts[ip], top, lefts[ip] + wid, bot)
        sub = d[(d["scenario"] == sc) & (d["indicator"] == ind)].set_index("tag")
        ref = 100 * sub.loc["ref100", "median"]
        for i in range(0, n, 2):
            ax.axhspan(i - 0.45, i + 0.45, facecolor=BANDG, lw=0, zorder=2)
        ax.axvline(0.0, color=GREY, lw=0.6, zorder=1)
        ax.axvline(ref, color=ORANGE, lw=0.65, ls=":", zorder=1)
        lo_all, hi_all = [0.0], [0.0]
        for i, (tag, _) in enumerate(S5_CASES):
            if tag not in sub.index:
                ax.text(ref, i - 0.057, "n.a.", ha="center", va="center_baseline", fontsize=7, color=GREY, zorder=4)
                continue
            m, lo, hi = (100 * sub.loc[tag, k] for k in ("median", "P2_5", "P97_5"))
            col = ORANGE if tag == "ref100" else NAVY
            ax.plot([lo, hi], [i, i], color=col, lw=1.0, solid_capstyle="projecting", zorder=3)
            ax.plot([m], [i], ls="none", marker="o", ms=4.6, mfc=col, mec=col, mew=0, zorder=4)
            lo_all.append(lo)
            hi_all.append(hi)
        ax.set_xlim(*_pad_lim(min(lo_all), max(hi_all), 0.12))
        ax.set_ylim(n, -1.0)
        ax.set_yticks(range(n))
        ax.set_yticklabels([lab for _, lab in S5_CASES] if ip == 0 else [])
        ax.tick_params(axis="y", length=0)
        _frame(ax)
        _letter(fig, W, H, lefts[ip] - 0.5, 129.5, "abcdef"[ip])
        _title(fig, W, H, lefts[ip], 251.0, ttl)
    _text_px(fig, W, H, 2531.0, 2036.5, "Paired change relative to the baseline of the same case (%)", ha="center",
             fontsize=8, color="#222222")
    with _mathtext_shrink():
        fig.savefig(out_png, dpi=DPI)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------
