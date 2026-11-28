# Data

The patient-level dataset is **not** distributed with this repository.
De-identified data are available from the corresponding author on reasonable
request, subject to institutional approval and the ethics approval of the study.

Place the study spreadsheet here as `dataset.xlsx`, or point the pipeline at
another location with the `HYPOTENSION_DATA` environment variable.

## Expected format

A single sheet with one row per patient. Every column except the outcome is used
as a predictor, so the sheet should contain only the outcome and the candidate
predictors: no identifiers and no post-induction variables.

| Column | Description |
| --- | --- |
| `hypotension` | **Required.** Binary outcome: `0` = no post-spinal hypotension, `1` = post-spinal hypotension within 15 min of intrathecal injection. The legacy spelling `hipotansiyon` is also accepted. |
| `syndecan_1` | **Required.** Preoperative serum syndecan-1 (ng/mL). It is kept in the `with_syndecan_1` predictor set and dropped in the `without_syndecan_1` set. |
| *(all remaining columns)* | Candidate predictors available at or before intrathecal injection (122 in the study, including `syndecan_1`), coded numerically. |

Handling rules:
- Rows with a missing outcome are dropped.
- Any outcome value other than 0/1 stops the run with an error.
- Non-numeric predictor values are converted to `NaN`.
- Missing predictor values are median-imputed within each training fold.
