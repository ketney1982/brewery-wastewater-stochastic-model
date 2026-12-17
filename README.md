# Stochastic model of fermentation-driven brewery wastewater

**Author:** Ketney Otto

The model is a discrete-event simulation of three virtual breweries (B1 small, B2 medium, B3 large). It generates wastewater discharge events from a fermenter-level production calendar, integrates flows and COD loads exactly at 15-min resolution, and evaluates 12 management scenarios (S0–S11). The main experiment is a hierarchical Monte Carlo design with 2000 Latin hypercube draws of 22 epistemic parameters × 20 operational realisations per configuration, using common random numbers. Four alternative model structures (M1 unrepresented organic load, M2 collection-system attenuation, M3 cellar-crew and CIP-station constraints, M4 all three) are compared with the reference structure M0 in paired designs. All results are model output conditional on secondary data and stated assumptions. They are not industrial measurements.

## Contents

| Folder | Content |
|---|---|
| `model/src/sbrew/` | Model package: events, discharge profiles, mixed tank and linear reservoir, scenarios, indicators, simulation, Monte Carlo driver |
| `model/config/` | `breweries.yaml`, `parameters.yaml`, `scenarios.yaml`, `calendars.yaml` (alternative operating calendars) |
| `model/tests/` | Verification tests (pytest) |
| `model/*.py`, `model/*.sh` | Simulation, structural family, robustness cases, Morris screening, benchmarking, statistical analysis, external temporal evaluation, code for the figures (`make_figures.py`) |
| `data/` | Secondary data extracted from publications (`extracted_data.csv`), data dictionary, licence register; `data/external_validation/`: frozen evaluation protocol and observed series |
| `results/Raw_Simulation/` | Run settings of every simulation run (`runs_metadata.csv`). The trajectory-level files (one row per trajectory and scenario, about 2 GB) are written here by the scripts but are not tracked by git (see `.gitignore`); `run_all.py` regenerates them with the fixed seeds |
| `results/Statistical/`, `results/Sensitivity/`, `results/Benchmarking/`, `results/ExternalValidation/` | Summary statistics, Morris screening, benchmark comparisons, external temporal evaluation |
| `docs/` | `PERFORMANCE.md`: profile, optimisations, equivalence evidence and timings |

The trajectory-level files are Parquet files (written by the scripts) or gzip-compressed CSV files (`python model/run_all.py --export-only`); pandas reads them with `pd.read_parquet(path)` and `pd.read_csv(path)`.

## Reproduction

The results of the article were generated with Python 3.11.16; the package versions used are pinned in `requirements.txt`. Seeds are fixed, and a rerun on another platform or package version may differ in the last digits of floating-point sums.

```bash
pip install -r requirements.txt
pytest -q model/tests            # verification tests
python model/run_all.py --quick  # smoke run (K = 20, R = 5)
python model/run_all.py          # full study: tests, simulations, statistical tables, CSV export and external temporal evaluation. No total time has been measured for the final code; the measured components and the one projection are listed in docs/PERFORMANCE.md
python model/make_figures.py     # figures of the article from results/ (see the script for the list)
bash model/run_calendars.sh      # alternative operating calendars under M0 and M4 (K = 200, R = 10; 2.1-2.9 min per run with 14 processes)
python model/analyze_calendars.py   # tables of the calendar runs in results/Statistical/
bash model/run_structural.sh      # structural family M0-M4, variants with water in the unrepresented streams, and the runs with one common absolute threshold (K = 200, R = 10)
python model/analyze_common_threshold.py   # tables of the common-threshold runs in results/Statistical/
python model/run_all.py --temporal-only   # external temporal evaluation and its analyses (needs the exported CSV files of the main experiment)
python model/run_external_validation.py                # external temporal evaluation (regenerates 4,000 S0 trajectories per configuration, then evaluates; cached by a hash key)
python model/run_external_validation_sensitivity.py    # sensitivity analyses of the external temporal evaluation (about 6 min with 12 processes; --skip-noise omits the noise runs)
python model/run_external_validation_observation.py    # analyses of the compared quantities, structures M0-M4 and sampling protocols (--stage levelD or --stage structures runs one part)
```

The worker count is set with the environment variable `SBREW_PROCESSES` (default 2; the timings above were measured with 14 and not with 2 processes). `run_simulation.py` has its own default of K = 1000; the main experiment of the article is run with `--K 2000` by `run_all.py`. The optional Numba package accelerates the mixed-tank kernel (`SBREW_NUMBA=0` disables it; see `docs/PERFORMANCE.md`). Figures use Fira Sans (`SBREW_FONT_DIR`, see `model/figures/figstyle.py`); without the font files DejaVu Sans is used.

The scripts write their output as Parquet files in `results/`. The summary tables in this repository (`results/Statistical`, `results/Benchmarking`, `results/Sensitivity`, `results/Aggregated`) are CSV files converted from those Parquet files without changing any value; the trajectory-level files are not part of the repository. Seeds are fixed (`SeedSequence([20261215, configuration, k + 1, r])` for realisations; structural draws `SeedSequence([20261215, configuration, 0, 777])`), so a rerun reproduces the published numbers.

## Data sources and licences

The values in `data/extracted_data.csv` are numbers taken from published sources. Each row gives the source, the exact location in the source and the licence (`data/License_Register.csv`). The original documents are not redistributed.

Code: MIT licence (`LICENSE`). Data in `data/` and `results/`: CC BY 4.0 (`LICENSE-DATA`).

## Citation

See `CITATION.cff`. Please cite the article once it is published.

## Acknowledgements

This research was supported by Google.org and the Google Cloud Research Credits program for the Gemini Academic Program.
