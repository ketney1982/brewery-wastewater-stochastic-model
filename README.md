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
| `cloud/` | Launcher and VM scripts to run the study on Google Compute Engine (`cloud/README.md`) |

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

## Running the full study

The whole study (`python model/run_all.py`: tests, main experiment, structural family, robustness cases, alternative calendars, attribution, sensitivity, benchmark, statistics, CSV export and external temporal evaluation) runs either on your own computer (route A) or on a Google Cloud virtual machine (route B). Both routes use the same code, seeds and design and write the same files to `results/`. A rerun on another platform can differ in the last digits of floating-point sums (see Reproduction).

| | A. Own computer | B. Google Cloud (96 vCPU VM) |
|---|---|---|
| Main experiment (K = 2000, R = 20, B1-B3) | 67 min (laptop, 14 processes) | 3.75 min of compute, about 5 min including VM start and transfer |
| Full study (`run_all.py`) | about 3.5-4.5 h (sum of the component times measured with 14 processes; the total was not measured) | @@FULL_TIME@@ |
| You need | Python 3.11, bash, 16 GB RAM, 10 GB of disk | a Google account with billing, the `gcloud` CLI, Python 3 |
| Cost | none | about 0.3 USD (main experiment), @@FULL_COST@@ |

### Route A: your own computer

Requirements: Python 3.11 (the article's results were generated with 3.11.16), `git`, and `bash` (Linux, macOS, or Git Bash from Git for Windows, because `run_all.py` calls `bash model/run_*.sh`). The peak memory measured in `docs/PERFORMANCE.md` was 3.7 GB with 16 workers (K = 120, R = 10); allow about 0.5 GB per worker plus a few GB for the main process. The trajectory files take about 2.3 GB.

```bash
git clone https://github.com/ketney1982/brewery-wastewater-stochastic-model.git
cd brewery-wastewater-stochastic-model
python -m venv .venv
source .venv/bin/activate                  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt numba==0.68.1 llvmlite==0.50.0     # Numba is optional and makes a process 2.1-2.3 times faster
export SBREW_PROCESSES=12                  # worker processes, about the number of physical cores; PowerShell: $env:SBREW_PROCESSES = 12
python model/run_all.py --quick            # smoke test: tests and K = 20, R = 5 (a few minutes)
python model/run_all.py                    # the full study; progress is printed step by step
python model/make_figures.py               # figures of the article from results/
```

The steps can also be run one at a time (see Reproduction). A step that fails stops `run_all.py`; after fixing the cause, rerun the single step or the whole script (the simulations are deterministic, so a rerun reproduces the same numbers). The file `.gitattributes` keeps the shell scripts with Unix line endings when the repository is cloned on Windows.

### Route B: Google Cloud

A virtual machine is created for each job (default `n2-highcpu-96`, 96 vCPU) and deleted when the job ends; nothing keeps running or billing between jobs. The launcher `cloud/sbrew_cloud.py` uses only the Python standard library. Details, safety limits and measured times: `cloud/README.md`.

1. Install the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install) and sign in: `gcloud auth login`.
2. Use a project with an active billing account (create one in the [console](https://console.cloud.google.com/), link billing, then `gcloud config set project PROJECT_ID`).
3. Check the CPU quota. The default machine needs 96 vCPU of the N2 family in the region (`europe-west4`); new projects often have less. `python cloud/sbrew_cloud.py setup` prints the quotas. With a lower quota, choose a smaller machine (for example `--machine n2-highcpu-32`; the time is roughly inversely proportional to the number of vCPUs up to about 56), or request an increase under *IAM & Admin > Quotas*.
4. One-time set-up (creates a storage bucket, a service account with access to that bucket only, and the environment image with Python 3.11.16 and the pinned packages; about 5 min):
   ```bash
   python cloud/sbrew_cloud.py setup
   python cloud/sbrew_cloud.py build-image
   ```
5. Run and collect the results:
   ```bash
   python cloud/sbrew_cloud.py run main        # the main experiment only
   python cloud/sbrew_cloud.py run all         # the full study (all of run_all.py)
   python cloud/sbrew_cloud.py merge RUN_ID    # copy the downloaded files into results/ (asks before overwriting)
   ```
   `run` prints the progress, downloads the results to `cloud_runs/RUN_ID/` and deletes the VM; `python cloud/sbrew_cloud.py status` shows VMs and runs, and `cleanup` deletes any VM left over.
6. To remove everything created by the set-up: delete the bucket (`gcloud storage rm -r gs://PROJECT_ID-sbrew`), the image (`gcloud compute images delete sbrew-env-HASH`) and the service account `sbrew-runner`.

## Data sources and licences

The values in `data/extracted_data.csv` are numbers taken from published sources. Each row gives the source, the exact location in the source and the licence (`data/License_Register.csv`). The original documents are not redistributed.

Code: MIT licence (`LICENSE`). Data in `data/` and `results/`: CC BY 4.0 (`LICENSE-DATA`).

## Citation

See `CITATION.cff`. Please cite the article once it is published.

## Acknowledgements

This research was supported by Google.org and the Google Cloud Research Credits program for the Gemini Academic Program.
