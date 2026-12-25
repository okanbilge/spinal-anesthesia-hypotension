#!/usr/bin/env bash
# External (last 20% by enrolment) scoring of the feature selection and PCA configurations shown in
# method_figures.py: each entry's best internal configuration, all nine models for the mean of nine and the
# three members for Mean of best 3. The list follows from the internal results; rerunning resumes.
# Usage: bash diagnostics/run_external_reduction.sh PYTHON
cd "$(dirname "$0")/.."
P="$1"; LOG=results/logs; mkdir -p "$LOG"

run() {  # MODE K MODEL_ID...; a native crash restarts the step
    for i in 1 2 3 4 5; do "$P" diagnostics/temporal_validation.py reduction "$@" && return 0; done
    return 1
}

(run 1 10 0 1 2 3 4 5 6 7 8) > "$LOG/external_pca10.log" 2>&1 &
(run 3 10 0 1 2 3 4 5 6 7 8) > "$LOG/external_mi10.log" 2>&1 &
(run 1 20 7; run 2 10 2) > "$LOG/external_pca_other.log" 2>&1 &
(run 2 20 4 5; run 3 5 6; run 2 5 0; run 1 50 0) > "$LOG/external_fs_other.log" 2>&1 &
wait
"$P" diagnostics/method_figures.py > "$LOG/external_reduction_figures.log" 2>&1
echo "ALL DONE $(date)" >> "$LOG/external_reduction_figures.log"
