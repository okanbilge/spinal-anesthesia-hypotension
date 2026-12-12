#!/usr/bin/env bash
# Rerun of feature mode 1 (PCA) after standardisation was moved before PCA. Rerunning resumes.
# Usage: bash diagnostics/run_pca.sh PYTHON
cd "$(dirname "$0")/.."
P="$1"; LOG=results/logs; mkdir -p "$LOG"

retry() {  # a native crash restarts the step; finished configurations are skipped
    for i in 1 2 3 4 5 6 7 8 9 10; do "$P" "$@" && return 0; done
    return 1
}

retry hypotension_pipeline.py run main --modes 1 --models 0 4 5 > "$LOG/pca_a.log" 2>&1 &
retry hypotension_pipeline.py run main --modes 1 --models 1 2 3 > "$LOG/pca_b.log" 2>&1 &
retry hypotension_pipeline.py run main --modes 1 --models 6 7 8 > "$LOG/pca_c.log" 2>&1 &
wait

{
    "$P" diagnostics/extra_models.py ensemble main
    "$P" hypotension_pipeline.py aggregate main
    "$P" hypotension_pipeline.py compare main procedural
    "$P" hypotension_pipeline.py compare main main_derived
    "$P" paper_analyses.py figures
    echo "ALL DONE $(date)"
} > "$LOG/pca_summary.log" 2>&1
