# Stochastic model of fermentation-driven brewery wastewater

**Author:** Ketney Otto

The model is a discrete-event simulation of three virtual breweries (B1 small, B2 medium, B3 large). It generates wastewater discharge events from a fermenter-level production calendar, integrates flows and COD loads exactly at 15-min resolution, and evaluates 12 management scenarios (S0–S11). The main experiment is a hierarchical Monte Carlo design with 1000 Latin hypercube draws of 22 epistemic parameters × 20 operational realisations per configuration, using common random numbers. Four alternative model structures (M1 unrepresented organic load, M2 collection-system attenuation, M3 cellar-crew and CIP-station constraints, M4 all three) are compared with the reference structure M0 in paired designs. All results are model output conditional on secondary data and stated assumptions. They are not industrial measurements.

## Contents

| Folder | Content |
|---|---|
| `model/src/sbrew/` | Model package: parameters, event generator (fermenter queue, packaging synchronisation, resource booking), discharge profiles, mixed tank and linear reservoir, scenarios, indicators, simulation and Monte Carlo driver |
| `model/config/` | `breweries.yaml` (B1–B3), `parameters.yaml` (epistemic priors, operational settings, structural ranges), `scenarios.yaml` (S0–S11, threshold families) |
| `model/tests/` | 89 verification tests (pytest): balances, recovered-beer chain, unrepresented-COD separation, CIP reuse inventory and its time of availability, inventories at the limits of the analysis window, window weights, staffing windows and resource booking, reproducibility |
| `model/*.py`, `model/*.sh` | Simulation, structural family, robustness cases, peak attribution, Morris screening, benchmarking, statistical analysis and the code for the figures of the article (`make_figures.py`) |
| `data/` | Secondary data extracted from publications (`extracted_data.csv`), excluded candidate sources, data dictionary and licence register |
| `results/Raw_Simulation/` | Trajectory-level results, one row per trajectory and scenario: main run `mc_main_<config>_<scenario>.csv.gz`; structural family `mc_struct_<M>_<config>.csv.gz`; robustness cases `mc_<case>_<config>.csv.gz`; masking surfaces `surface_<tag>_<config>.csv.gz`; run settings in `runs_metadata.csv` |
| `results/Statistical/` | Summary statistics, paired differences, exceedance curves by threshold family, masking surface, decision robustness and dominance, variance decomposition, convergence, precision check, scenario rankings, peak attribution, robustness and structural comparisons |
| `results/Sensitivity/` | Morris screening results (summary and raw evaluations) |
| `results/Benchmarking/` | Benchmark comparisons (main, supplementary and normative sets) for M0 and M1–M4 |

The `.csv.gz` files are gzip-compressed CSV files. pandas reads them directly with `pd.read_csv(path)`.

## Reproduction

The results of the article were generated with Python 3.11.16; the package versions used are pinned in `requirements.txt`. Seeds are fixed, and a rerun on another platform or package version may differ in the last digits of floating-point sums.

```bash
pip install -r requirements.txt
pytest -q model/tests            # verification tests
python model/run_all.py --quick  # smoke run (K = 20, R = 5)
python model/run_all.py          # full study, tests to statistical tables and CSV export (a few hours on 2 CPU cores)
python model/make_figures.py     # figures of the article from results/ (see the script for the list)
```

The scripts write their trajectory-level output as Parquet files in `results/`. The CSV files in this repository were converted from those Parquet files without changing any value. Seeds are fixed (`SeedSequence([20261215, configuration, k + 1, r])` for realisations; structural draws `SeedSequence([20261215, configuration, 0, 777])`), so a rerun reproduces the published numbers.

## Corrections relative to the first deposit (commit 6c58076)

The code and results in this repository are those used for the article. The results were regenerated with the corrected code described below; every table and figure of the article and of the Supplementary Material was rebuilt from them.

* Unrepresented organic load (structures M1 and M4) is tracked separately from the represented COD; scenarios act on the represented COD only, and source attributions (fermentation share, FPDI, `structural_attribution.csv`) assign the unrepresented COD to its own origin.
* Beer saved by S7, S10 and S11 is propagated through transfer, bright-beer tank and packaging (residual film, packaging loss, packaging water) and counted as production when it is packaged.
* CIP final-rinse reuse (S4, S11) is an explicit inventory: a cleaning cannot draw more than the stock held when it starts, and the final rinse of a cleaning joins the stock only when that cleaning has ended (start plus duration), so overlapping cleanings of the same kind cannot use each other's rinse. Under M3 and M4 cleanings do not overlap and the results are unchanged; in the main experiment (M0) the change of SFWC in S4 and S11 is below 0.6% in every trajectory.
* The trajectory-level results report the inventories at the limits of the analysis window: rinse water and COD held in the CIP stores (`cip_stock_start_m3`, `cip_stock_end_m3`, `cip_stock_start_kg`, `cip_stock_end_kg`) and recovered beer credited to the window from before its start (net production gain of batches transferred earlier and packaged in the window, `bbt_beer_in_hL`) or still held in the bright-beer tank at its end (gross volume returned to the tank by batches not yet packaged, `bbt_beer_out_hL`). The stock columns are inventories at instants (a rinse is in the store once its cleaning has ended; a draw counts once its cleaning has started). `cip_inv_V_m3` and `cip_inv_M_kg` are the older columns: the stock after every cleaning of the generated horizon, including cleanings that run or start after the end of the window, so they can differ from `cip_stock_end_*`; the article refers to the `cip_stock_*` columns.
* The microbrewery values of Peterson et al. (2022) in `data/extracted_data.csv` and in the benchmark notes refer to the first half of 2018, not to a year.
* The held-influent coefficient of variation (benchmark BM17) uses a holding tank that attenuates volume and COD mass consistently.
* A cellar operation must start inside a staffed window; the share of operations that end after the window is recorded (`ops_beyond_shift`).
* Packaging starts in the first packaging shift that begins at least 24 h after transfer.
* Window weights of volume and mass are recomputed after the scenario has been applied.
* 89 verification tests (40 before); `model/make_figures.py` and `model/figures/` draw the figures from `results/`; `runs_metadata.csv` records the software versions of every run.

## Data sources and licences

The values in `data/extracted_data.csv` are numbers taken from published sources. Each row gives the source, the exact location in the source and the licence (`data/License_Register.csv`). The original documents are not redistributed.

Code: MIT licence (`LICENSE`). Data in `data/` and `results/`: CC BY 4.0 (`LICENSE-DATA`).

## Citation

See `CITATION.cff`. Please cite the article once it is published.

## Acknowledgements

This research was supported by Google.org and the Google Cloud Research Credits program for the Gemini Academic Program.
