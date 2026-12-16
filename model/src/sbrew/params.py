# Author: Ketney Otto
"""Parameter handling: configuration loading, epistemic sampling and physically derived quantities.

Units: volumes in hL unless stated, masses in kg COD, concentrations in g/L (= kg/m3) internally,
reported in mg/L. Times in hours.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import numpy as np
import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"

ETHANOL_DENSITY = 0.7893          # g/mL at 20 C
COD_ETHANOL = 96.0 / 46.07        # g O2 / g ethanol: C2H5OH + 3 O2 -> 2 CO2 + 3 H2O  (= 2.084)
BEER_DENSITY = 1.010              # kg/L, assumption D


def load_yaml(name: str) -> dict:
    with open(CONFIG_DIR / name, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def epistemic_names(par: dict | None = None) -> list[str]:
    par = par or load_yaml("parameters.yaml")
    return list(par["epistemic"].keys())


def nominal(par: dict | None = None) -> Dict[str, float]:
    par = par or load_yaml("parameters.yaml")
    return {k: float(v["nominal"]) for k, v in par["epistemic"].items()}


def from_unit(u: np.ndarray, par: dict | None = None) -> list[Dict[str, float]]:
    """Map points of the unit hypercube (n x p) to parameter dictionaries (uniform priors)."""
    par = par or load_yaml("parameters.yaml")
    names = epistemic_names(par)
    out = []
    for row in np.atleast_2d(u):
        d = {}
        for x, k in zip(row, names):
            spec = par["epistemic"][k]
            lo, hi = float(spec["low"]), float(spec["high"])
            if spec["dist"] == "loguniform":
                d[k] = float(np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo))))
            else:
                d[k] = lo + x * (hi - lo)
        out.append(d)
    return out


def sample_epistemic(n: int, rng: np.random.Generator, par: dict | None = None) -> list[Dict[str, float]]:
    """Latin hypercube sample of the epistemic parameters (independent uniform priors)."""
    par = par or load_yaml("parameters.yaml")
    p = len(epistemic_names(par))
    u = np.empty((n, p))
    for j in range(p):
        u[:, j] = (rng.permutation(n) + rng.random(n)) / n
    return from_unit(u, par)


@dataclass
class Derived:
    C_beer: float        # g COD / L beer
    C_wort: float        # g COD / L cold wort
    slurry_COD_per_kg: float   # kg COD per kg slurry (cells + interstitial beer)
    slurry_beer_L_per_kg: float  # interstitial beer volume (L) per kg slurry
    slurry_cells_COD_per_kg: float


def derive(th: Dict[str, float]) -> Derived:
    """Physically derived parameters (evidence class C)."""
    ethanol_gL = th["ABV_pct"] * 10.0 * ETHANOL_DENSITY                # g ethanol / L
    extract_gL = th["real_extract_pct"] * 10.0 * BEER_DENSITY          # g extract / L
    C_beer = ethanol_gL * COD_ETHANOL + extract_gL * th["k_extract"]
    P = th["plato_wort"]
    sg = 1.0 + P / (258.6 - 0.88 * P)                                  # Plato -> specific gravity
    C_wort = P * 10.0 * sg * th["k_extract"]
    dm = th["yeast_DM"]
    wet_cell_frac = min(1.0, dm / (1.0 - th["cell_water"]))           # kg wet cells / kg slurry
    beer_kg = 1.0 - wet_cell_frac                                       # interstitial liquid (kg/kg)
    beer_L = beer_kg / BEER_DENSITY
    cells_cod = dm * th["k_COD_yeast"]
    slurry_cod = cells_cod + beer_L * C_beer / 1000.0
    return Derived(C_beer, C_wort, slurry_cod, beer_L, cells_cod)
