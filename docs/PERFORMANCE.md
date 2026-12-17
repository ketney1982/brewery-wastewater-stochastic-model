# Performance audit and optimisation (16 December 2026)

Scope: make the hierarchical Monte Carlo cheaper **without changing any result**. Not changed: the global Latin hypercube,
the epistemic/aleatory structure (K = 2000, R = 20), paired scenarios, common random numbers, the original seeds
`SeedSequence([20261215, cfg_id, k+1, r])`, the three threshold families (family B is still computed per epistemic draw), the
resolution (15 min), the number of scenarios (S0-S11) and the structures (M0-M4). Nothing was recalibrated.

Hardware used for every figure below: Intel Core i7-10870H (8 cores, 16 threads), 63.8 GB RAM, NVMe SSD, Windows 11 (laptop; the
all-core clock is throttled). Python 3.11.16, NumPy 2.4.6, pandas 2.3.3, SciPy 1.17.1; Numba 0.68.1 (optional).

## 1. Where the time went (single process, cProfile, B2 / B3)

| Function | share of CPU time |
|---|---|
| `equalization.mixed_tank` (sequential Python loop; scenarios S8, S9) | 36.6 % / 28.2 % |
| `events.generate` (event table; Python-level `add`, `dur`, `_lognorm`) | 11.3 % / 26.6 % |
| `indicators.exceedance` (per capacity, per family) | 10.7 % / 8.3 % |
| `simulate.masking_surface` | 7.3 % / 5.6 % |
| `indicators.tpaf`, `simulate.series`, `scenarios.apply` | 3-5 % each |

Disk and memory are not limiting: building the result table in the parent takes 0.7 s for 4 000 trajectories, the whole run needs
about 0.5 GB per worker. The limit is CPU: on this laptop the parallel throughput saturates at about 4-5 times the speed of one
process (16 hardware threads, thermal throttling), so only less work per trajectory helps.

## 2. Changes (all verified identical, section 4)

1. `mixed_tank`: the recurrence is sequential, so it is compiled with Numba (`fastmath=False`, same operations in the same order;
   per call 11.1 ms to 0.18 ms). Numba is **optional**: without it (or with `SBREW_NUMBA=0`, or if compilation fails, which
   raises a `RuntimeWarning`) the identical pure-Python loop runs.
2. `indicators.exceedance_many`: all capacities of one family in one pass (2-D comparisons; exact integer counts; the EOL sums keep
   the original summation order). `monte_carlo` and `simulate` use it for families A, B and C.
3. `simulate.masking_surface`: aggregation to each monitoring interval once instead of once per capacity (same keys, same order).
4. `simulate.run`: instantaneous concentration and native-resolution TPAF computed once per scenario and reused.
5. `events.py`: cached log-normal parameters, one tuple per event instead of eight list appends, block-generated uniforms for
   durations (`rng.random(1024)` scaled, proven equal to `rng.uniform`; the stream is consumed in the same order).
6. `monte_carlo.run_design`: optional **checkpointing and cache** (`checkpoint_dir`, `chunk`): blocks of consecutive draws are
   stored atomically under a directory named by a SHA-256 of the inputs, the seeds, the code and configuration files and the
   library versions; a rerun skips valid blocks, a corrupt or stale block is recomputed, and the table is assembled in the order of
   k. Worker count and chunk size are not part of the key and cannot change the result. Workers start with single-threaded
   numerical libraries and a compiled kernel.

Examined and not adopted: shared memory (no large shared array exists); `fastmath` (changes sums in the last bits and was
not validated); more vectorisation of `events.generate` (the random stream would change); GPU (the loops are sequential).
Parquet with ZSTD was measured on a stored result file (`mc_main_B2_S0`, 40 000 x 192): 24.3 MB against 29.2 MB for
CSV.gz, read 0.43 s against 2.94 s, bit-exact round trip. The pipeline keeps CSV.gz as its interface (the repository ignores
Parquet), so this is a possible later change, not part of this one.

## 3. Timings (same machine, same trajectories, original against optimised)

Single process, throughput of one `_task` (all 12 scenarios per trajectory):

| Configuration | original (traj/s) | optimised, Numba (traj/s) | speed-up | optimised, no Numba | speed-up |
|---|---|---|---|---|---|
| B1 | 8.0 | 17.1 | 2.1 x | - | - |
| B2 | 8.4 | 19.2 | 2.3 x | - | - |
| B3 | 5.6 | 12.0 | 2.1 x | 7.9 | 1.4 x |

All cores, B3, R = 10, steady state (pool start-up and first task excluded, 560-1 120 trajectories):

| Workers P | original (traj/s) | optimised (traj/s) | speed-up | efficiency, original / optimised |
|---|---|---|---|---|
| 1 | 6.1 | 12.6 | 2.1 x | 100 % / 100 % |
| 8 | 29.8 | 48.2 | 1.6 x | 61 % / 48 % |
| 12 | 28.2 | 51.7 | 1.8 x | 39 % / 34 % |
| 14 | 28.1 | 51.6 | 1.8 x | 33 % / 29 % |
| 16 | - | 52.1 | - | - / 26 % |

Best against best: 29.8 traj/s (original, P = 8) to 51.7 traj/s (optimised, P = 12), **1.7 x**. Whole-run wall time including
pool start-up (B3, K = 120, R = 10, 1 200 trajectories, optimised): P = 1 108.4 s (457 MB peak), 4 47.2 s (1.3 GB), 6 38.7 s
(1.7 GB), 8 36.5 s (2.1 GB), 10 34.5 s (2.5 GB), 12 30.6 s (2.9 GB), 14 31.0 s (3.3 GB), 16 32.0 s (3.7 GB). Use P = 12.

**The target of 3-5 x was not reached by software alone.** What was demonstrated is 2.1-2.3 x per process and 1.7 x on all cores
of this machine. Projected for a full rerun of the main experiment (120 000 trajectories, 12 scenarios): about 39 min against the
67 min documented for the original code. The largest saving in practice is incremental reuse (section 5).

## 4. Equivalence evidence (tolerances fixed in advance)

* Compiled tank kernel against the original loop: 300 random cases, volume and mass arrays and final states identical
  (bit-for-bit), also through the fallback path.
* Vectorised EOL sums against the original: 2 649 rows, 0 differences. Block-generated uniforms: 800 000 draws, 0 differences.
* `_task` (all R realisations of an epistemic draw, all scenarios, family-B thresholds) against the original code over a panel of
  nine cases (B1/B2/B3, structures M0, M1 with water, M3, M4, dt = 30 min, first-flush mass profile, K = 3 R = 3): 7 452 rows and
  213 273 cells, identical keys, key order, dtypes and values (0 cells different).
* `run_design` (B1, K = 30, R = 4): original code against optimised code run serially, with 3 workers, with 2 workers and
  checkpoints of 7 draws, and resumed with 4 workers after two blocks were deleted: all five tables identical
  (`pandas.testing.assert_frame_equal(check_exact=True)`).
* The regenerated validation trajectories (12 000: B1/B2/B3, every 10th draw of the K = 2000 hypercube, all R = 20) reproduce the
  stored main-experiment S0 results with a maximum relative difference of 1.4e-15 (round-off; 23-99 % of the values bit-identical,
  depending on the quantity and configuration); `results/ExternalValidation/reproduction_check.csv`. The **original** code shows the
  same behaviour against the stored files (480 values checked: 64 % bit-identical, maximum 1.05e-15), so the difference comes from the
  build that wrote the stored files (CPU/NumPy summation order), not from the optimisation.
* `model/tests/test_performance.py` (13 tests) repeats these checks (golden values from the original code at 1e-12 relative, serial
  against parallel, worker count, completeness and duplicates, resume, corrupt block, cache key). Suite after the later
  additions (alternative calendars, sampling operators, `run_all.py`): 217 tests pass in 50.6 s with Numba (126 existing + 91 new);
  without Numba (`SBREW_NUMBA=0`) 215 pass in 46.3 s and the 2 Numba-specific tests are skipped.

## 5. Incremental computation

The external validation needed S0 only, so it reused the 2 000 x 20 stored S0 rows of each configuration for everything that the
stored columns already contain (area concentrations, mean concentration) and regenerated just 4 000 of the 40 000 trajectories per
configuration (10 %), with their original seeds, in 34-55 s per configuration on 12 workers. A cache key that includes the code, the
configuration files and the library versions prevents a stale block from being reused after a change.

## 6. Alternative calendars and sampling protocols

Measured with the optimised code (Numba) and `SBREW_PROCESSES=14` on the machine above. None of these values is projected.

| Step | Script | Measured time |
|---|---|---|
| Alternative operating calendars, one run (3 configurations, K = 200, R = 10, 12 scenarios) | `model/run_calendars.sh` | 2.1-2.9 min (6 runs: 3 calendars x M0, M4; Python 3.11.16 with Numba) |
| Frozen temporal validation (4 000 regenerated S0 trajectories per configuration and the evaluation) | `model/run_external_validation.py` | 4 min 24 s |
| Observation operators, structures M0-M4, sampling protocols (`--stage structures`) | `model/run_external_validation_observation.py` | 24 min 45 s |

**Environment check.** A first set of the six calendar runs was made with another interpreter (system Python 3.13.5, NumPy 2.2.6, pandas 2.2.3, SciPy 1.16.1, no Numba), because `run_calendars.sh` called `python` from the PATH. The six runs were repeated in the environment of all other experiments (Python 3.11.16, NumPy 2.4.6, pandas 2.3.3, SciPy 1.17.1) with the same code, design and seeds. Beer volume and SFWC were identical in all 432 000 rows (18 files of 24 000 trajectory-scenario rows); every other numeric column agreed to a relative difference of at most 5e-14 of the column maximum (round-off), and the decision tables (`calendar_decisions.csv`, `calendar_integrated_failure_modes.csv`) were identical. The repository now contains the results of the repeated runs. The shell scripts use the interpreter named in `PYTHON` (set by `run_all.py` to its own) and print it at the start.

The 67 min for the main experiment were measured with the original code; the 39 min quoted in section 3 for the optimised code
is a projection and has not been measured. The sampling operators add the level-B statistics of hourly grab samples and the
composites for every clock time of the first sample to the trajectory record without changing the frozen descriptors
(`model/tests/test_calendars.py` checks that offset 0 reproduces the stored values to a relative 1e-12).
