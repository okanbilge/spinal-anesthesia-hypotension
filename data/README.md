# Data

The patient-level dataset is **not** distributed with this repository.

Place the study spreadsheet here as `dataset.xlsx`, or point the pipeline at
another location with the `HYPOTENSION_DATA` environment variable.

## Expected format

A single sheet, one row per patient, all columns numeric.

| Column | Description |
| --- | --- |
| `hypotension` | Binary outcome, `0` = no hypotension, `1` = hypotension. The legacy spelling `hipotansiyon` is also accepted. |
| `syndecan_1` | Optional biomarker. When present it is included in the `with_syndecan_1` arm and dropped in the `without_syndecan_1` arm. |
| *(all remaining columns)* | Predictors. Missing values are median-imputed inside each training fold. |

Rows with a missing outcome are dropped. Non-numeric predictor values are
coerced to `NaN` and then imputed.

Access to the original dataset is subject to the ethics approval of the study;
please contact the corresponding author.
