# Data feasibility of the industrial temporal validation (16 December 2026)

Every value was classified as **original** (printed number), **digitised, vector** (coordinates recovered exactly from a vector drawing),
**digitised, raster** (read from an embedded image with an axis calibration and an error estimate), **aggregate/secondary**, **author-simulated**
or **assumed**. Nothing was interpolated or fabricated. Licences: `data/License_Register.csv`; records: `data/extracted_data.csv` (R045–R055);
excluded candidates: `data/excluded_records.csv`.

| Source | What it offers | Data class | Resolution | Used for | Limits |
|---|---|---|---|---|---|
| Wusiman (2021), Fig. 4-5 | flow by weekday (7 values) and mean weekday profile of 24 hourly flows with error bars | original (labels) + digitised vector; labels reproduced within 0.053 m3/d | hourly (weekday mean) | level A | flow meter excludes waste yeast, waste beer and first fermenter rinse; weekday means and the weekend ratio were already used in benchmarking (not independent); error-bar type inferred (±1 SD) |
| Xu et al. (2022), Fig. 5a | 300 hourly inlet COD values of a brewery treatment station (720 collected) | digitised raster (62 markers + 238 column estimates; calibration residual ≤ 1.5 mg/L; assumed noise 20 mg/L) | hourly | level B | no flow; equalisation unknown; 300 of 720 hours plotted; data availability "not applicable" |
| Mielcarek et al. (2013), Table 1 | COD mean, SD, min, max of five production departments of an 800,000 hL/yr plant | original | campaign statistics | level D | no volumes; malt house outside the model boundary; samples from department sink basins in 24-h cycles at department-specific intervals, not flow-weighted; COD measured on filtered samples (comparable to total COD only if the particulate fraction is small) |
| Hubert et al. (2015), Table 2 | GEV fits of COD of bottle-washer, case-washer and vacuum-pump effluent | original (verified on the page image) | event samples | level D (D3) | sample-weighted mixture (n = 45, 14, 51); packaging events only; the three quantiles share one model interval |
| UNEP/UNIDO Audit and Reduction Manual (1991) | daily aggregates of a brewery case study | secondary (values checked on the page images, PDF p. 47) | daily | context only | no sub-daily data |
| Zenodo 14967871 (ULTIMATE D1.4) | mixed brewery and food-industry wastewater after equalisation | figures only | not tabulated | excluded | not separable by source |

## Level classification

| Level | Question | Class | Reason |
|---|---|---|---|
| A | hydraulic dynamics | partial | one small plant; excluded streams; weekday means not independent |
| B | COD dynamics at a treatment inlet | partial | one 300-h window; no flow; unknown equalisation |
| C | organic load of one plant (flow × COD) | **impossible** | no source gives flow and COD of the same plant at sub-daily resolution |
| D | departmental COD concentrations (plausibility; the contribution of fermentation to the load cannot be tested) | partial | one plant, concentrations only, no volumes |
| E | TPAF, TCEP, TRMI, POLR, PCC, EOL | **impossible** | require synchronised sub-daily load; only the P99/mean concentration ratio is available as a proxy (inside B) |

Repository search (16 December 2026; Zenodo, OSF, OpenAIRE, DataCite, general web search): no public dataset with synchronised
sub-daily flow and COD of a brewery with an operations log was found. Closest leads (Kalundborg Zenodo 14826489; Heineken Addis Ababa
data = SHUM2024, already used; a Michigan craft-beverage report that could not be verified) are recorded in `data/excluded_records.csv`.
