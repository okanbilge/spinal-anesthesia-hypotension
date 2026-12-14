#!/usr/bin/env bash
# External (last 20% by enrolment) scoring of the feature selection and PCA configurations shown in
# method_figures.py: each entry's best internal configuration, all eight models for Mean of 8 and the three
# members for Mean of best 3. The list follows from the internal results; rerunning resumes.
# Usage: bash diagnostics/run_external_reduction.sh PYTHON
cd "$(dirname "$0")/.."
P="$1"; LOG=results/logs; mkdir -p "$LOG"

run() {  # MODE K MODEL_ID...; a native crash restarts the step
    for i in 1 2 3 4 5; do "$P" diagnostics/temporal_validation.py reduction "$@" && return 0; done
    return 1
}

(run 1 50 1 2 3 4 5 6 7 8) > "$LOG/external_pca50.log" 2>&1 &
(run 2 10 1 2 3 4 5 6 7 8) > "$LOG/external_fs10.log" 2>&1 &
(run 1 10 6 7; run 1 20 1 5 8) > "$LOG/external_pca_other.log" 2>&1 &
(run 2 20 2; run 3 10 1 3; run 3 20 7) > "$LOG/external_fs_other.log" 2>&1 &
wait
"$P" diagnostics/method_figures.py > "$LOG/external_reduction_figures.log" 2>&1
echo "ALL DONE $(date)" >> "$LOG/external_reduction_figures.log"
