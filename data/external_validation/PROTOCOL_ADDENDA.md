# Addenda to the frozen validation protocol

Addenda clarify rules that the frozen protocol left open. Each is dated and was written before the model-side
trajectories of this validation had been generated or looked at. The frozen file is not edited.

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
