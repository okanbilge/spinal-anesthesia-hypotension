#!/usr/bin/env bash
# Temporal validation. Usage: bash diagnostics/run_temporal.sh PYTHON
cd "$(dirname "$0")/.."
P="$1"; LOG=results/logs; mkdir -p "$LOG"
for e in main procedural; do
    (for i in 1 2 3 4 5 6 7 8 9 10; do "$P" diagnostics/temporal_validation.py run "$e" && break; done) > "$LOG/temporal_$e.log" 2>&1 &
done
wait
"$P" diagnostics/temporal_validation.py summary > "$LOG/temporal_summary.log" 2>&1 && echo "ALL DONE $(date)" >> "$LOG/temporal_summary.log"
