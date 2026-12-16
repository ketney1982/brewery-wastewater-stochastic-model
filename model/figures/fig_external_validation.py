# Author: Ketney Otto
"""Figure 7 of the brewery-wastewater study: industrial temporal validation (Levels A, B and D).

    fig7(repo, out_png)   (a) weekday hourly flow profile, observed (Wusiman 2021, Fig. 4-5B) against the model band, B1 and B2
                          (b) CV of hourly COD after a mixed tank of residence time tau, observed (Xu et al. 2022) against the model band
                          (c) lag-1 autocorrelation of the same series
                          (d) departmental mean COD (Mielcarek et al. 2013) against the model band of the area flow-weighted COD, B3
figS6(repo, out_png): provenance and quality of the observed series (reads <repo>/data/external_validation/*.csv only).
fig7 reads <repo>/results/ExternalValidation/*.csv only. Writes the PNG (600 dpi) and, next to it, a vector PDF and a TIFF.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                   # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import figstyle                                                    # noqa: E402
from figstyle import ORANGE, BLUE, NAVY, GREY, LBLUE, BAND         # noqa: E402

OBS = "#111111"


def _tau_order(streams):
    def key(s):
        return 0.0 if s.startswith("raw") else float(s.split("=")[1].rstrip("h"))
    return sorted(streams, key=key)


def fig7(repo, out_png):
    figstyle.apply()
    plt.rcParams.update({"axes.labelsize": 9.2, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2})
    ev = os.path.join(repo, "results", "ExternalValidation")
    m = pd.read_csv(os.path.join(ev, "external_validation_metrics.csv"))
    prof = pd.read_csv(os.path.join(ev, "level_A_hourly_profile_band.csv"))
    obsB = pd.read_csv(os.path.join(ev, "level_B_observed_statistics.csv")).set_index("statistic")
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 6.4))
    fig.subplots_adjust(left=0.125, right=0.985, top=0.93, bottom=0.095, wspace=0.42, hspace=0.62)
    # (a) hourly profile
    ax = axs[0, 0]
    for cfg, col in (("B1", LBLUE), ("B2", BLUE)):
        d = prof[(prof.config == cfg) & (prof.stream == "wash")].sort_values("hour")
        ax.fill_between(d.hour + 0.5, d.model_P2_5, d.model_P97_5, color=col, alpha=0.25, lw=0)
        ax.plot(d.hour + 0.5, d.model_P50, color=col, lw=1.6, label=f"{cfg} model, median and 95% band")
    d = prof[(prof.config == "B2") & (prof.stream == "wash")].sort_values("hour")
    ax.plot(d.hour + 0.5, d.observed, color=OBS, lw=1.4, marker="o", ms=3.2, label="Observed (weekday mean)")
    ax.axhline(1, color=GREY, lw=0.7, ls=":")
    ax.set_xlim(0, 24); ax.set_xticks([0, 6, 12, 18, 24]); ax.set_ylim(0, 7)
    ax.set_xlabel("Hour of day"); ax.set_ylabel("Hourly flow / profile mean")
    ax.legend(fontsize=7.0, loc="upper right", handlelength=1.4)
    # (b), (c) tau panels
    for ax, stat, lab, logy in ((axs[0, 1], "B1_cv", "CV of hourly COD", True), (axs[1, 0], "B2_acf1", "Lag-1 autocorrelation", False)):
        sub = m[(m.level == "B") & (m.metric == stat)]
        streams = _tau_order(sub.stream.unique())
        x = np.arange(len(streams))
        for cfg, col, dx in (("B1", LBLUE, -0.18), ("B2", BLUE, 0.0), ("B3", NAVY, 0.18)):
            s = sub[sub.config == cfg].set_index("stream").loc[streams]
            ax.vlines(x + dx, s.model_P2_5, s.model_P97_5, color=col, lw=3.2, alpha=0.55)
            ax.plot(x + dx, s.model_P50, "_", color=col, ms=6, mew=1.6, label=cfg)
        key = "cv" if stat == "B1_cv" else "acf1"
        ax.axhline(obsB.loc[key, "point"], color=OBS, lw=1.3)
        ax.axhspan(obsB.loc[key, "block_bootstrap_lo"], obsB.loc[key, "block_bootstrap_hi"], color=OBS, alpha=0.10, lw=0)
        ax.set_xticks(x); ax.set_xticklabels(["raw"] + [s.split("=")[1].rstrip("h") for s in streams[1:]])
        ax.set_xlabel("Mixed-tank residence time (h)"); ax.set_ylabel(lab)
        if logy:
            ax.set_yscale("log")
        else:
            ax.set_ylim(-0.1, 1.02)
    axs[0, 1].legend(fontsize=7.2, ncol=3, loc="upper right", columnspacing=0.8, handlelength=0.9)
    axs[0, 1].text(0.03, 0.05, "line: observed; band: block-bootstrap 95%", transform=axs[0, 1].transAxes, fontsize=6.8, color="#444444")
    # (d) departments
    ax = axs[1, 1]
    d1 = m[(m.level == "D") & (m.config == "B3") & (m.metric == "D1_area_flow_weighted_COD_mgL")].copy()
    d1["dep"] = d1.stream.str.split(" -> ").str[0].str.replace("racking_kegging", "racking/kegging").str.replace("_", " ")
    y = np.arange(len(d1))[::-1]
    ax.hlines(y, d1.model_P2_5, d1.model_P97_5, color=BLUE, lw=6, alpha=0.35)
    ax.plot(d1.model_P50, y, "|", color=BLUE, ms=11, mew=2)
    ax.plot(d1.observed, y, "o", color=OBS, ms=5)
    ax.hlines(y, (d1.observed - d1.obs_SD).clip(lower=d1.obs_min), (d1.observed + d1.obs_SD).clip(upper=d1.obs_max), color=OBS, lw=1.0)
    ax.set_xscale("log"); ax.set_yticks(y); ax.set_yticklabels(d1.dep)
    ax.set_xlabel("COD (mg L$^{-1}$)")
    ax.plot([], [], "o", color=OBS, ms=5, label="Observed mean, ±1 SD (limited to the range)")
    ax.plot([], [], "|", color=BLUE, ms=9, mew=2, label="Model B3: median and 95% band")
    ax.legend(fontsize=6.8, loc="lower center", bbox_to_anchor=(0.45, 1.0), handlelength=1.0)
    for a_, t in zip(axs.ravel(), "abcd"):
        bb = a_.get_position()
        fig.text(bb.x0 - 0.115, bb.y1 + 0.035 if t in "ab" else bb.y1 + 0.075, t, fontsize=13, fontweight="bold")
    base, _ = os.path.splitext(out_png)
    fig.savefig(out_png, dpi=600)
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def figS6(repo, out_png):
    """Figure S6: provenance and quality of the observed series (no model output).
    (a) Xu et al. (2022) Fig. 5a, hourly inlet COD digitised from the embedded raster image (marker detections and column-based estimates);
    (b) Wusiman (2021) Fig. 4-5A, weekday means as printed and as recovered from the vector drawing, with the error bars read from the drawing;
    (c) Wusiman (2021) Fig. 4-5B, mean weekday hourly profile recovered from the vector drawing."""
    figstyle.apply()
    d = os.path.join(repo, "data", "external_validation")
    xu = pd.read_csv(os.path.join(d, "xu2022_fig5a_inlet_COD_digitised.csv"))
    wa = pd.read_csv(os.path.join(d, "wusiman2021_fig4-5A_weekday_means.csv"))
    wb = pd.read_csv(os.path.join(d, "wusiman2021_fig4-5B_weekday_hourly_profile.csv"))
    fig = plt.figure(figsize=(7.4, 6.0))
    gs = fig.add_gridspec(2, 2, left=0.095, right=0.985, top=0.905, bottom=0.095, hspace=0.5, wspace=0.34)
    ax = fig.add_subplot(gs[0, :])
    ax.plot(xu.timestamp, xu.COD_mg_L, color=GREY, lw=0.8, zorder=1)
    for meth, col, lab in (("marker", ORANGE, "marker detected (62)"), ("column", BLUE, "column-based estimate (238)")):
        q = xu[xu.method == meth]
        ax.plot(q.timestamp, q.COD_mg_L, "o", ms=2.6, color=col, label=lab, zorder=2)
    ax.axhline(xu.COD_mg_L.mean(), color=OBS, lw=0.8, ls=":")
    ax.set_xlabel("Hour of the plotted window"); ax.set_ylabel("Inlet COD (mg L$^{-1}$)"); ax.set_xlim(0, 300)
    ax.legend(fontsize=7.4, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    err = pd.read_csv(os.path.join(d, "xu2022_fig5a_digitisation_error.csv"))        # marker vs column estimate in 62 bins
    sd_dig = float((err.column_mg_L - err.marker_mg_L).std(ddof=1))
    ax.text(0.01, 0.04, "digitisation error (marker vs column estimate, 62 bins): SD %.1f mg L$^{-1}$; dotted line: mean" % sd_dig,
            transform=ax.transAxes, fontsize=7.4)
    ax = fig.add_subplot(gs[1, 0])
    x = np.arange(len(wa))
    ax.vlines(x, wa.errbar_low_m3_per_d, wa.errbar_high_m3_per_d, color=GREY, lw=1.2)
    ax.plot(x - 0.12, wa.printed_label_m3_per_d, "o", color=OBS, ms=5, label="printed label")
    ax.plot(x + 0.12, wa.recovered_from_vector_m3_per_d, "x", color=ORANGE, ms=6, mew=1.6, label="recovered from vector")
    ax.set_xticks(x); ax.set_xticklabels([w[:3] for w in wa.weekday]); ax.set_ylabel("Daily flow (m$^{3}$ d$^{-1}$)")
    ax.legend(fontsize=7.4, loc="lower left")
    ax = fig.add_subplot(gs[1, 1])
    ax.fill_between(wb.hour_of_day + 0.5, wb.errbar_low_m3_per_d, wb.errbar_high_m3_per_d, color=LBLUE, alpha=0.35, lw=0)
    ax.plot(wb.hour_of_day + 0.5, wb.flow_m3_per_d, color=BLUE, lw=1.4, marker="o", ms=3)
    ax.set_xlim(0, 24); ax.set_xticks([0, 6, 12, 18, 24]); ax.set_xlabel("Hour of day"); ax.set_ylabel("Flow (m$^{3}$ d$^{-1}$, hourly mean)")
    for a_, t in zip(fig.axes, "abc"):
        bb = a_.get_position()
        fig.text(bb.x0 - 0.075, bb.y1 + 0.02, t, fontsize=13, fontweight="bold")
    base, _ = os.path.splitext(out_png)
    fig.savefig(out_png, dpi=600)
    fig.savefig(base + ".pdf")
    fig.savefig(base + ".tiff", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    fig7(sys.argv[1], sys.argv[2])
