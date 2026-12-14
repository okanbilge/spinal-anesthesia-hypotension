#!/usr/bin/env bash
# Manuscript analyses, the seed check and the figures. Usage: bash diagnostics/run_paper.sh PYTHON
cd "$(dirname "$0")/.."
P="$1"; LOG=results/logs; mkdir -p "$LOG"
for s in importance permutation seeds; do "$P" paper_analyses.py "$s" > "$LOG/paper_$s.log" 2>&1 & done
(for i in 1 2 3 4 5 6 7 8 9 10; do "$P" diagnostics/seed_check.py 2026 && break; done) > "$LOG/seed_2026.log" 2>&1 &
wait
{
    "$P" paper_analyses.py figures
    "$P" diagnostics/temporal_validation.py figure
    "$P" diagnostics/method_figures.py
    echo "ALL DONE $(date)"
} > "$LOG/paper_figures.log" 2>&1
