#!/usr/bin/env bash
# Exploratory round: derived features, FLAML and the mean ensemble. Rerunning resumes.
# Usage: bash diagnostics/run_exploratory.sh PYTHON
cd "$(dirname "$0")/.."
P="$1"
LOG=results/logs
mkdir -p "$LOG"

retry() {  # a native crash restarts the step; finished configurations are skipped
    for i in 1 2 3 4 5 6 7 8 9 10; do "$P" "$@" && return 0; done
    return 1
}

# Create folds and manifests before the parallel steps.
for e in main_derived procedural_derived; do
    "$P" -c "import hypotension_pipeline as hp; hp.HypotensionClassifier('$e').load_data()" || exit 1
done

retry hypotension_pipeline.py run main_derived > "$LOG/main_derived.log" 2>&1 &
retry hypotension_pipeline.py run procedural_derived > "$LOG/procedural_derived.log" 2>&1 &
for e in main procedural main_derived procedural_derived; do
    retry diagnostics/extra_models.py flaml "$e" > "$LOG/flaml_$e.log" 2>&1 &
done
wait

{
    for e in main procedural main_derived procedural_derived; do
        "$P" diagnostics/extra_models.py ensemble "$e"
        "$P" hypotension_pipeline.py aggregate "$e"
    done
    "$P" hypotension_pipeline.py compare main procedural
    "$P" hypotension_pipeline.py compare main_derived procedural_derived
    "$P" hypotension_pipeline.py compare main main_derived
    echo "ALL DONE $(date)"
} > "$LOG/exploratory_summary.log" 2>&1
