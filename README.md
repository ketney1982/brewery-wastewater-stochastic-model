# Stochastic model of fermentation-driven brewery wastewater

**Author:** Ketney Otto

The model is a discrete-event simulation of three virtual breweries (B1 small, B2 medium, B3 large). It generates wastewater discharge events from a fermenter-level production calendar, integrates flows and COD loads exactly at 15-min resolution, and evaluates 12 management scenarios (S0–S11). The main experiment is a hierarchical Monte Carlo design with 2000 Latin hypercube draws of 22 epistemic parameters × 20 operational realisations per configuration, using common random numbers. Four alternative model structures (M1 unrepresented organic load, M2 collection-system attenuation, M3 cellar-crew and CIP-station constraints, M4 all three) are compared with the reference structure M0 in paired designs. All results are model output conditional on secondary data and stated assumptions. They are not industrial measurements.

## Contents

| Folder | Content |
|---|---|
| `model/src/sbrew/` | Model package: parameters, event generator (fermenter queue, packaging synchronisation, resource booking), discharge profiles, mixed tank and linear reservoir, scenarios, indicators, simulation and Monte Carlo driver |
| `model/config/` | `breweries.yaml` (B1–B3), `parameters.yaml` (epistemic priors, operational settings, structural ranges), `scenarios.yaml` (S0–S11, threshold families) |
| `model/tests/` | 167 verification tests (pytest; 165 plus 2 skipped without the optional Numba package): balances, recovered-beer chain, unrepresented-COD separation, CIP reuse inventory and its time of availability, inventories at the limits of the analysis window, window weights, staffing windows and resource booking, reproducibility; equivalence of the accelerated implementation with the reference implementation (`test_performance.py`, `golden_original_code.json`); metrics, protocol freeze and reproduction of the external validation (`test_external_validation.py`); its post-hoc sensitivity analyses (`test_extval_sensitivity.py`) |
| `model/*.py`, `model/*.sh` | Simulation, structural family and its variants with water-carrying unrepresented load (`run_structural.sh`), robustness cases, peak attribution, Morris screening, benchmarking, statistical analysis (including `analyze_classD.py`, `analyze_integrated.py` and `analyze_m1volume.py`) the industrial temporal validation (`run_external_validation.py`) and the code for the figures of the article (`make_figures.py`) |
| `data/` | Secondary data extracted from publications (`extracted_data.csv`), excluded candidate sources, data dictionary and licence register |
| `results/Raw_Simulation/` | Trajectory-level results, one row per trajectory and scenario: main run `mc_main_<config>_<scenario>.csv.gz`; structural family `mc_struct_<M>_<config>.csv.gz`; robustness cases `mc_<case>_<config>.csv.gz`; masking surfaces `surface_<tag>_<config>.csv.gz`; run settings in `runs_metadata.csv` |
| `results/Statistical/` | Summary statistics, paired differences, exceedance curves by threshold family, masking surface, decision robustness and dominance, variance decomposition, convergence, precision check, scenario rankings, peak attribution, robustness and structural comparisons, `classD_dependence.csv` and `classD_rank_stability.csv` (paired effects within terciles of each engineering-assumption parameter), `integrated_failure_modes.csv` (integrated scenarios by baseline excess), `m1_volume_*.csv` (structures M1 and M4 with water carried by the unrepresented sources) |
| `results/Sensitivity/` | Morris screening results (summary and raw evaluations) |
| `results/Benchmarking/` | Benchmark comparisons (main, supplementary and normative sets) for M0 and M1–M4 |
| `results/ExternalValidation/` | Industrial temporal validation: per-statistic metrics with the 95% model interval, verdicts by level and configuration, implied residence times, reproduction check; post-hoc sensitivity analyses (`sensitivity_*.csv`: digitisation noise, decision rules, department assignment, error-bar readings, Level A discordances) |
| `data/external_validation/` | Frozen validation protocol (`VALIDATION_PROTOCOL.md`, `PROTOCOL_ADDENDA.md`, SHA-256 manifest `PROTOCOL_FREEZE.txt`; Addendum 2 is post hoc), observed series recovered from vector or raster figures, `xu2022_fig5a_digitisation_error.csv` (marker versus column estimate in 62 bins; created after the freeze), `DATA_FEASIBILITY.md` |
| `docs/` | `PERFORMANCE.md`: profile, optimisations, equivalence evidence and timings |

The `.csv.gz` files are gzip-compressed CSV files. pandas reads them directly with `pd.read_csv(path)`.

## Reproduction

The results of the article were generated with Python 3.11.16; the package versions used are pinned in `requirements.txt`. Seeds are fixed, and a rerun on another platform or package version may differ in the last digits of floating-point sums.

```bash
pip install -r requirements.txt
pytest -q model/tests            # verification tests
python model/run_all.py --quick  # smoke run (K = 20, R = 5)
python model/run_all.py          # full study, tests to statistical tables and CSV export; about 2.5-3 h with SBREW_PROCESSES=14 (main experiment 67 min; see the docstring of run_all.py)
python model/make_figures.py     # figures of the article from results/ (see the script for the list)
python model/run_external_validation.py            # industrial temporal validation (regenerates 4,000 S0 trajectories per configuration, then evaluates; cached by a hash key)
python model/make_figures.py --only fig7           # Figure 7 of the article (needs results/ExternalValidation/)
python model/run_external_validation_sensitivity.py   # post-hoc sensitivity analyses of the temporal validation (about 6 min with 12 processes; --skip-noise omits the noise runs)
```

The worker count is set with the environment variable `SBREW_PROCESSES` (default 2; the timings above were measured with 14 and not with 2 processes). `run_simulation.py` has its own default of K = 1000; the main experiment of the article is run with `--K 2000` by `run_all.py`.

The scripts write their trajectory-level output as Parquet files in `results/`. The CSV files in this repository were converted from those Parquet files without changing any value. Seeds are fixed (`SeedSequence([20261215, configuration, k + 1, r])` for realisations; structural draws `SeedSequence([20261215, configuration, 0, 777])`), so a rerun reproduces the published numbers.

## Changes in the second revision (K = 2000)

* The main experiment was repeated with K = 2000 outer draws (a new Latin hypercube sample, 40,000 trajectories per configuration and scenario), because the run with K = 1000 missed one of the 18 pre-specified precision criteria (median FWCOD of B1, standard error 1.01% of the median). All 18 criteria are met with K = 2000 (`results/Statistical/precision_check.csv`). Against the earlier run the median paired effects differ by at most 1.4 percentage points (0.7 for the key indicators) and the baseline medians of the key indicators by at most 1.1%. The structural, robustness, attribution and Morris results were not recomputed, because the changes to the code leave their results unchanged (a comparison of the previous and the new code with K = 12, R = 4, structures M0 and M4, all three configurations, gave identical trajectory-level output in all 192 columns).
* New option `--extra_conc C` of `run_simulation.py` (structures M1 and M4): each kg of unrepresented COD is released together with 10/C hL of additional fresh water (C in g/L); the default 0 reproduces the earlier definition exactly. Runs `m1v5`, `m1v10`, `m1v20`, `m4v5`, `m4v10`, `m4v20` (K = 200, R = 10) are started by `run_structural.sh`.
* New analyses: dependence of the paired effects on the 13 engineering-assumption parameters (`analyze_classD.py`), failure frequencies of the integrated scenarios split by baseline excess (`analyze_integrated.py`) and the structures with water-carrying unrepresented sources, including their benchmark comparisons (`analyze_m1volume.py`).
* 126 verification tests (89 in the deposit of 2026-12-15, 40 in the first).

### Independent re-execution

The code was run in a new virtual environment created from `requirements.txt` (Python 3.11.16). All 126 tests passed (59 s). The smoke run `run_all.py --quick` ran to completion. The reference design of the robustness experiments (`ref100`: K = 100, R = 10) was simulated again with 3 worker processes instead of 14 and its trajectory-level output was identical to the stored output in every value. The main experiment was not repeated. Dependencies that `requirements.txt` does not pin (pillow, contourpy, fonttools and others) were installed in the versions current on that day.

## Third revision: industrial temporal validation and performance

* **Industrial temporal validation** (`model/run_external_validation.py`, `model/src/sbrew/extval.py`, `results/ExternalValidation/`). Published hourly flow and COD series (Wusiman 2021, Xu et al. 2022) and departmental COD statistics (Mielcarek et al. 2013, Hubert et al. 2015) were compared with the baseline S0 **without recalibration**, according to a protocol frozen before any model statistic was computed (`data/external_validation/VALIDATION_PROTOCOL.md`, hashes in `PROTOCOL_FREEZE.txt`). Outcome: levels A (hydraulic) and B (COD dynamics) and D (fermentation contribution) are *partial*, with verdicts *not supported*, *inconclusive* and *mixed*; levels C (organic load of one plant) and E (sub-daily indicators) are *impossible* with the available data. Discordances are reported as such. The 12,000 regenerated S0 trajectories (every tenth Latin hypercube draw × 20 realisations, original seeds) reproduce the stored main run to a relative difference of 1.4e-15 (`results/ExternalValidation/reproduction_check.csv`).
* **Performance** (`docs/PERFORMANCE.md`). A compiled mixed-tank kernel (optional Numba; `SBREW_NUMBA=0` disables it), vectorised exceedance counting and masking surface, cached log-normal parameters and block-generated random numbers raise the serial throughput by a factor of 2.1–2.3 (1.4 without Numba) and the all-core throughput by 1.7 (12 processes recommended); the speed-up target of 3–5 was **not** reached. Every result is identical to the reference implementation (exact `assert_frame_equal` on K = 30, R = 4 designs for 1, 2, 3 and 4 workers and after resuming from checkpoints). `run_design(..., checkpoint_dir=...)` and `run_simulation.py --checkpoint_dir DIR --chunk N` store hash-keyed chunks of finished draws and resume an interrupted run without recomputing them.
* **Post-hoc sensitivity analyses** (`model/run_external_validation_sensitivity.py`, Addendum 2 of the protocol, written after the verdicts were known): white noise of 0, 20, 26.9 and 53.9 mg/L added to the model COD series (26.9 mg/L is the standard deviation of the difference between the column-based and the marker estimates of the digitised Xu et al. series, `model/extraction/digitize_xu2022_fig5a.py`), alternative decision rules, alternative assignments of racking and kegging, and alternative readings of the Wusiman error bars. No frozen verdict was changed: Level A stays not supported under every rule, Level B stays inconclusive up to 26.9 mg/L, Level D is mixed or not supported depending on the thresholds. The protocol was frozen after the observed series had been inspected and its time stamps are internal to the repository; this cannot be remedied afterwards.
* Figures 7 and S6 are drawn with Fira Sans like the other figures (`SBREW_FONT_DIR`, see `model/figures/figstyle.py`); without the font files DejaVu Sans is used.
* 167 verification tests (126 + 13 performance and equivalence + 20 external validation + 8 sensitivity analyses).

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
* 126 verification tests (89 before, 40 in the first deposit); `model/make_figures.py` and `model/figures/` draw the figures from `results/`; `runs_metadata.csv` records the software versions of every run.

## Data sources and licences

The values in `data/extracted_data.csv` are numbers taken from published sources. Each row gives the source, the exact location in the source and the licence (`data/License_Register.csv`). The original documents are not redistributed.

Code: MIT licence (`LICENSE`). Data in `data/` and `results/`: CC BY 4.0 (`LICENSE-DATA`).

## Citation

See `CITATION.cff`. Please cite the article once it is published.

## Acknowledgements

This research was supported by Google.org and the Google Cloud Research Credits program for the Gemini Academic Program.
