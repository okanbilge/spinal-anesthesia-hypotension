# Data

The patient-level data are **not** distributed with this repository.
De-identified data are available from the corresponding author on reasonable
request, subject to institutional approval and the ethics approval of the study.

Place the two study spreadsheets here:

| File | Rows | Columns |
| --- | --- | --- |
| `okan_dataset_ana_v2.xlsx` | 370 | `hypotension` + 114 predictors known before spinal injection |
| `okan_dataset_islemsel_v2.xlsx` | 370 | the same + 9 variables set during the spinal procedure |

Both files have the same rows, in the same order, and the same outcome. The
pipeline records each file's SHA-256 checksum in `run_manifest.json`.

## Expected format

A single sheet with one row per patient and no identifier column. Every column
except the outcome is used as a predictor.

| Column | Description |
| --- | --- |
| `hypotension` | **Required.** `0` = no post-spinal hypotension, `1` = post-spinal hypotension within 15 min of intrathecal injection. |
| `syndecan_1` | **Required.** Preoperative serum syndecan-1 (ng/mL). Kept in the `with_syndecan_1` predictor set and dropped in the `without_syndecan_1` set. |
| `psh_var`, `psh_bilinmiyor` | Hypotension at a previous spinal anesthetic: yes; no previous spinal or unknown. Both `0` means a previous spinal without hypotension. |
| *(all remaining columns)* | Candidate predictors, coded numerically. |

Handling rules:
- A missing or non-0/1 outcome stops the run; no patient is dropped.
- Non-numeric predictor values are converted to `NaN`.
- Missing predictor values are median-imputed within each training fold.
