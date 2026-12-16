# Addenda to the frozen validation protocol

Addenda clarify rules that the frozen protocol left open. Addendum 1 is dated and was written before the model-side
trajectories of this validation had been generated or looked at. **Addendum 2 was written after the frozen verdicts were known
and is a post-hoc record, not a pre-specification.** The frozen file is not edited.

## Addendum 1 (2026-12-16, before model-side generation)

1. **Which configuration decides a verdict.** The protocol evaluates B1, B2 and B3. The Wusiman plant (design flow 40 m3/d,
   about 46 m3/d on weekdays, about 13 000 m3/yr) lies between the model's B1 and B2 sizes, and the Xu and Mielcarek plants differ
   again. No configuration is chosen after the results. Rules:
   * Level A: the verdict is reported for B1 and B2 (stream W_wash); the headline verdict is the **less favourable** of the two. B3 is
     reported for completeness.
   * Level B: the headline verdict is *supported* only if it is supported for all three configurations, *not supported* only if it is
     not supported for all three, otherwise *inconclusive*.
   * Level D: B3 (800 000 hL/yr plant) is the primary configuration, as in the protocol; B1 and B2 are reported.
2. **Level A, statistic A4** is circular: the model values are shifted by the observed value, `((x - obs + 12) mod 24) - 12`, and the
   band must contain 0.
3. **Level B windows.** 300-h windows are taken from the 90-day analysis window (7 per trajectory); the transient of the tank
   comparators is removed because the tanks run through the 28-day warm-up (672 h, longer than the 240-h maximum residence time).
   Hours without flow have an undefined concentration and are excluded from the statistics of the raw stream.
4. **Not used for a verdict:** the Kolmogorov-Smirnov and Wasserstein distances between standardised hourly distributions are
   computed for the best-matching comparator as a description only.

## Addendum 2 (post hoc, 2026-12-16T12:26:48Z; after the frozen verdicts, the manuscript text and a first expert review)

This addendum is not a pre-specification. It records sensitivity analyses that were written after the frozen verdicts were known, to
measure how far those verdicts depend on choices that the protocol had to make. None of them replaces a frozen verdict, changes a model
parameter or adds a comparison to a verdict. Code: `model/run_external_validation_sensitivity.py`; outputs:
`results/ExternalValidation/sensitivity_*.csv`; summary: Supplementary Table S22.

1. **Digitisation error of the Xu et al. series.** The frozen protocol assumed independent noise of 20 mg/L (SD). After the freeze the
   digitiser was extended (`model/extraction/digitize_xu2022_fig5a.py`) to write, for the 62 bins with a detected marker, the marker-centre
   estimate and the column-based estimate side by side (`xu2022_fig5a_digitisation_error.csv`, created after the freeze and not part of
   the frozen set). The extended script reproduces the frozen observation file byte for byte. The SD of the difference (26.9 mg/L)
   is taken as an empirical figure. Level B is recomputed with white noise of SD 0, 20, 26.9 and 53.9 mg/L added to the **model**
   series (same trajectories and seeds as the frozen evaluation, stride 10; noise seeded by `[20261215, cfg, k+1, r, 4242]`), and
   the observation is left as digitised. White noise ignores correlation between the errors of neighbouring columns, so the analysis is
   an approximation.
2. **Decision thresholds.** Levels A, B and D are re-evaluated with other thresholds (shares, 99 % interval, statistic sets, residence-time
   limit, leave-one-out in both directions). The frozen thresholds remain the verdicts.
3. **Level D mapping.** The assignment of Mielcarek's racking/kegging department to the model's cellar area was an assumption of the
   protocol. Four other assignments (fermentation area, packaging area, cellar plus packaging, fermentation plus cellar) are evaluated.
4. **Wusiman error bars.** The thesis does not define the bars of Figure 4-5. The frozen analysis reads them as +-1 SD of the daily values;
   the 95 % confidence interval and the standard error of about 130 weekday replicates are evaluated as alternatives.
5. **Level A discordances.** The position of each observed statistic in the model distribution (percentile, ratio to the median) is listed.

The pre-inspection of the observed series before the freeze (see `PROTOCOL_FREEZE.txt`) and the internal nature of the time stamps cannot be
repaired afterwards; they are disclosed in the manuscript and in Supplementary Note S6.
