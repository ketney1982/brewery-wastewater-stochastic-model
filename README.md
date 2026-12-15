# Stochastic model of fermentation-driven brewery wastewater

Code and data for the manuscript *"Beyond Water Efficiency: Stochastic Modeling of Fermentation-Driven Wastewater Pollution and Environmental Sustainability in the Brewing Industry"* (O. Ketney, M.-L. Păcală, M. Begea; submitted to *Sustainability*).

Repository: https://github.com/ketney1982/brewery-wastewater-stochastic-model

The model is a discrete-event simulation of three virtual breweries (B1 small, B2 medium, B3 large). It generates wastewater discharge events at 15-min resolution, computes flows, COD loads and concentrations, and evaluates 12 management scenarios (S0–S11) with a hierarchical Monte Carlo design: 500 Latin hypercube draws of 21 epistemic parameters × 20 aleatory realisations per configuration, using common random numbers. All results are model output conditional on secondary data and stated assumptions. They are not industrial measurements.

## Contents

| Folder | Content |
|---|---|
| `model/src/sbrew/` | Model package: parameters, event generator, discharge profiles, mixed tank, scenarios, indicators, simulation and Monte Carlo driver |
| `model/config/` | `breweries.yaml` (B1–B3), `parameters.yaml` (priors, aleatory and simulation settings), `scenarios.yaml` (S0–S11) |
| `model/tests/` | 22 verification tests (pytest) |
| `model/*.py`, `model/run_robustness.sh` | Simulation, sensitivity (Morris), peak attribution, benchmarking, robustness and statistical analysis scripts |
| `data/` | Secondary data extracted from publications (`extracted_data.csv`), excluded candidate sources, data dictionary and licence register |
| `results/Raw_Simulation/` | Trajectory-level results, one row per trajectory and scenario (`mc_main_<config>_<scenario>.csv.gz`; robustness cases `mc_<case>_<config>.csv.gz`), with the run settings in `runs_metadata.csv` |
| `results/Statistical/` | Summary statistics, paired differences, exceedance curves, variance decomposition, convergence, precision check, scenario rankings, peak attribution, robustness |
| `results/Sensitivity/` | Morris screening results (summary and raw evaluations) |
| `results/Benchmarking/` | Main and supplementary benchmark comparisons; peak-flow and departmental-volume run |
| `results/Aggregated/` | Events, fermenter cycles and 15-min series of the representative trajectories |

The `.csv.gz` files are gzip-compressed CSV files. pandas reads them directly with `pd.read_csv(path)`.

## Reproduction

Python 3.13; package versions are pinned in `requirements.txt`.

```bash
pip install -r requirements.txt
pytest -q model/tests            # verification tests
python model/run_all.py --quick  # smoke run (K = 20, R = 5)
python model/run_all.py          # full study (about 1 h on 2 CPU cores)
```

The scripts write their trajectory-level output as Parquet files in `results/`. The CSV files in this repository were converted from those Parquet files without changing any value. The seeds are fixed (`SeedSequence([20261215, configuration, k + 1, r])`), so a rerun reproduces the published numbers.

## Data sources and licences

The values in `data/extracted_data.csv` are numbers taken from published sources. Each row gives the source, the exact location in the source and the licence (`data/License_Register.csv`). The original documents are not redistributed.

Code: MIT licence (`LICENSE`). Data in `data/` and `results/`: CC BY 4.0 (`LICENSE-DATA`).

## Citation

See `CITATION.cff`. Please cite the article once it is published.
