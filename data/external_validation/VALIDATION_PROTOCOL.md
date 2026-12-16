# Multi-source external temporal validation: pre-specified protocol

Author: Ketney Otto. Status: FROZEN before any model-versus-observation statistic was computed (SHA-256 and UTC time in
`PROTOCOL_FREEZE.txt`). Any later deviation is written in `PROTOCOL_ADDENDA.md`, never by editing this file.

## 0. What was seen before the freeze (disclosure)

* The observed series and summary statistics of Xu et al. (2022, Fig. 5a) and Wusiman (2021, Fig. 4-5) were extracted and
  inspected. No model output had been compared with them. The model-side outputs that this protocol needs were generated
  after the freeze.
* The model, its priors, its 22-parameter Latin hypercube (K = 2000) and the R = 20 aleatory realisations are those of the
  completed main experiment. **There is no recalibration, refitting or tuning of any kind.** Code changes made in the same
  working session are performance changes only and were verified to give bit-identical results (see `docs/PERFORMANCE.md`).
* Wusiman (2021) is **not independent** for the weekend/weekday ratio (already benchmark BM08/BM09) and for the 4-grab
  composites (BM04-BM07). Those comparisons are repeated here only for completeness and are labelled non-independent.
  The weekday day-of-week shape, the hourly profile and the day-to-day variability were not used before.
* Mielcarek et al. (2013) and Hubert et al. (2015) were supplied as full texts but never used numerically by the model or
  its benchmark. Xu et al. (2022) was not used before.

## 1. Data classes (every value is labelled)

| Class | Meaning | Sources here |
|---|---|---|
| original | numbers printed in a table or the text | Mielcarek Table 1-2; UNEP/UNIDO case study; Wusiman daily means (printed labels) |
| digitised-vector | read from the vector graphics of the PDF (exact plotted coordinates) | Wusiman Fig. 4-5A, 4-5B |
| digitised-raster | read from an embedded raster image, with an error estimate | Xu Fig. 5a |
| fitted | parameters of distributions fitted by the authors | Hubert Tables 1-2 |
| secondary / assumed | none is used as an observation | - |

No value is interpolated, imputed or smoothed. Missing information is recorded as missing.

## 2. Levels, classes and hard caps

Each level is classed **complete / partial / inconclusive / impossible**. A class is assigned by the rules below, not by the
look of the agreement.

* **A (hydraulic).** Wusiman. Cap: *partial* (the measured stream excludes waste yeast, waste beer and first fermenter rinse,
  which are hauled off site; the model stream has to be re-defined; one metric is non-independent).
* **B (COD dynamics).** Xu. Cap: *partial* (inlet of a treatment station, equalisation unknown, no flow, 300 plotted hours,
  raster figure).
* **C (organic load, same plant).** Needs synchronised flow and COD from one plant at sub-daily resolution. No source provides
  raw series (Wusiman: flow hourly but only aggregate means published; COD every 14 days). Class: **impossible**.
* **D (fermentation contribution).** Mielcarek (departmental COD concentrations; no volumes), Hubert (bottling-line COD
  distributions). Cap: *partial*; shares of volume/load and their timing cannot be tested.
* **E (indicators TPAF, TCEP, TRMI, POLR, PCC, EOL).** Exceedance indicators need a sub-daily load series with a design
  threshold. Class: **impossible**, except the peak-concentration proxy P99/mean, which is evaluated inside Level B.

## 3. Model side (fixed)

* Configurations B1, B2, B3 (10 000, 100 000, 1 000 000 hL/yr), structure M0, scenario S0, resolution 15 min, 28-day
  warm-up discarded, 90-day window (13 weeks, Monday-aligned).
* Outer draws: every 10th draw of the global K = 2000 hypercube (k = 0, 10, ..., 1990, 200 draws) crossed with R = 20
  realisations, seeds `SeedSequence([20261215, cfg_id, k+1, r])` (the original seeds). 4 000 trajectories per configuration.
  The S0 descriptors of these trajectories are compared cell by cell with the stored main-experiment results (reproduction
  check); a mismatch beyond 1e-9 relative stops the analysis.
* For every statistic the model distribution is the pooled distribution over the 4 000 trajectories; reported are P2.5, P50,
  P97.5 (and P0.5, P99.5 for the sensitivity of the verdict).
* **Decision rule for a scalar statistic:** *consistent* if the observed value lies in [P2.5, P97.5]; otherwise *discordant*.
  Always reported: observed/median ratio, percentile of the observed value, band width relative to the median
  (informativeness). A statistic whose band is wider than 2 x its median is labelled *weakly informative*.

## 4. Level A (Wusiman 2021)

Observed: 7 weekday means (m3/d) with error bars, 24 hourly weekday means with error bars. The error bars are read as +/-1 SD
(inferred: the lower bars of Saturday and Sunday are negative, which excludes a confidence interval of a positive mean
computed on the log scale; not stated in the thesis; used only in A6).

Model stream definition (fixed): **W_wash** = discharge of event types cip_ferm, cip_bbt, filt, packaging, utility, bh_rinse
(water for cleaning and packaging, closest to the treated stream); **W_all** = all S0 events (upper bracket). W_wash is the
primary stream. Absolute volumes are NOT tested (boundary and size differ); only dimensionless statistics:

* A1 weekend/weekday ratio of daily volume (Sat, Sun against Mon-Fri). Non-independent.
* A2 coefficient of variation among the five weekday means.
* A3 peak/mean and trough/mean of the weekday mean hourly profile (24 values): two statistics.
* A4 flow-weighted circular mean hour of the weekday hourly profile.
* A5 band coverage: fraction of the 24 hours at which the observed profile (divided by its own mean) lies inside the
  model P2.5-P97.5 band of the normalised weekday profile; *consistent* if >= 0.75.
* A6 (supplementary) day-to-day CV of the hourly flow: mean over hours of the between-day SD divided by the mean profile.
  Observed value from the error bars (inferred as SD).

Level A verdict from the five independent statistics A2, A3 (two), A4, A5: >= 4 consistent: **supported**; 2-3: **mixed**;
<= 1: **not supported**. The class stays *partial* whatever the verdict.

## 5. Level B (Xu 2022)

Observed: 300 consecutive hourly inlet COD values (digitised-raster). Observed statistics: mean, CV, lag-1, 6, 12, 24 ACF,
P99/mean, standardised P5 and P95. Uncertainty of the observation: (i) digitisation, 1 000 replicates with independent normal
noise of 20 mg/L (SD; marker versus column estimates and calibration residuals), (ii) sampling, moving-block bootstrap
(block 24 h, 1 000 replicates). Both intervals are reported; the decision uses the point estimate.

Model comparators (fixed): hourly flow-weighted concentration of S0 (C_raw) and the stream after a perfectly mixed constant-volume
tank with residence time tau in {6, 12, 24, 36, 72, 120, 240} h (volume and mass attenuated alike, linear reservoir; tau = 12 h
corresponds to the S9 tank of 0.5 mean daily flows). Statistics are computed on non-overlapping 300-h windows of the 90-day
window (7 windows per trajectory), pooled.

* B1 CV, B2 lag-1 ACF, B3 lag-24 ACF, B4 P99/mean, each against the band for every tau.
* B5 mean concentration of the raw S0 stream (flow-weighted) against its band (levels differ between plants; secondary).
* **Implied homogenisation time:** the set of tau for which B1, B2 and B3 are all consistent. If the set is empty, the
  observed stream is more homogeneous (CV) or more persistent (ACF) than every comparator up to 240 h, which is reported as a
  discordance, not removed.
* Level B verdict: **supported** if the set is non-empty and contains a tau <= 120 h; **inconclusive** if the set is non-empty
  only for tau > 120 h or the bands of all comparators overlap (no discrimination); **not supported** otherwise. The raw
  (unattenuated) model dynamics cannot be tested by these data, and this is stated in the manuscript whatever the verdict.

## 6. Level D (Mielcarek 2013, Hubert 2015)

* D1 area flow-weighted COD of the model: FWCOD x COD_share(area) / V_share(area), from the stored main-experiment S0 results
  (all 2000 x 20 trajectories). Mapping: brewhouse -> brewhouse; fermentation house -> fermentation; racking/kegging -> cellar;
  bottling -> packaging. The malt house is not modelled. Primary configuration B3 (the plant produces 800 000 hL/yr);
  B1 and B2 reported. Observed = departmental mean COD (Table 1); consistent if in [P2.5, P97.5]. The observed
  samples were sink-basin grab samples over 24-h cycles (>= 3), so the mean is read as a time-aggregated concentration.
* D2 rank concordance (Kendall tau, n = 4) between the observed departmental means and the model medians; descriptive only.
* D3 Hubert: sample-weighted mixture of the three fitted COD distributions (bottle washer n = 45, case washer n = 14,
  vacuum pump n = 51; Table 2) compared with the event-level COD concentration of the model packaging events (event-weighted
  P5, P50, P95). Consistent if each observed quantile lies in the model P2.5-P97.5 band of that quantile.
* Level D verdict: share of consistent comparisons among D1 (4 departments, B3) and D3 (3 quantiles): >= 70 %: supported;
  40-69 %: mixed; < 40 %: not supported. Class stays *partial*.

## 7. Statistics that are not used

No RMSE, NSE, KGE or point-by-point error on any series: the observed and the simulated series are not synchronised and the
simulated ones are independent stochastic realisations. No fitting of model parameters to any observation.

## 8. Reporting

All metrics, consistent or not, are written to `results/ExternalValidation/*.csv` and tabulated in the Supplementary
Material. The verdicts above are reproduced verbatim by `model/run_external_validation.py`.
