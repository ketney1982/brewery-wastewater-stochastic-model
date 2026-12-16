# Author: Ketney Otto
"""Shared matplotlib style for the figures of the study (Fira Sans, blue/orange palette, 600 dpi).

Fira Sans (SIL Open Font License) is not distributed with this repository: download it from Google Fonts and place the
.ttf files in model/figures/fonts or point the environment variable SBREW_FONT_DIR to them; without it DejaVu Sans is
used and the label widths differ slightly from the published figures."""
import os
import matplotlib as mpl
from matplotlib import font_manager as fm

ORANGE, BLUE, NAVY, GREY, LBLUE, BAND = "#E4572E", "#3A6599", "#1B2F4E", "#8C8C8C", "#7A97BF", "#E7EEF7"
FONT_DIR = os.environ.get("SBREW_FONT_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts"))


def apply():
    if os.path.isdir(FONT_DIR):
        for f in os.listdir(FONT_DIR):
            if f.lower().endswith((".ttf", ".otf")):
                fm.fontManager.addfont(os.path.join(FONT_DIR, f))
    mpl.rcParams.update({
        "font.family": ["Fira Sans", "DejaVu Sans"], "font.size": 9.5, "axes.labelsize": 11,
        "axes.edgecolor": "#444444", "axes.linewidth": 0.9, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": "#444444", "ytick.color": "#444444", "text.color": "#222222", "axes.labelcolor": "#222222",
        "mathtext.fontset": "custom", "mathtext.rm": "Fira Sans", "mathtext.it": "Fira Sans:italic",
        "mathtext.bf": "Fira Sans:bold", "savefig.dpi": 600, "figure.dpi": 100, "figure.facecolor": "white",
        "savefig.facecolor": "white", "legend.frameon": False, "axes.unicode_minus": True,
    })
