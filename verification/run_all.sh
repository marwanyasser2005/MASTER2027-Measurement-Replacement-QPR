#!/bin/bash
# Repeats every check and writes its output next to the script. Usage: bash verification/run_all.sh [workers]
cd "$(dirname "$0")/.." || exit 1
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1; W=${1:-4}; export LOG=$(mktemp)
run() { local n=$1 t=$SECONDS; shift; if python "verification/$n.py" "$@" >"verification/$n.txt" 2>&1; then echo "ok   $n ($((SECONDS-t)) s)"; else echo "FAIL $n"; echo "$n" >>"$LOG"; fi; }
export -f run
printf '%s\n' "proposition_2 ." "proposition_3 ." "selected_noisy_circuits ." "audit_protocol ." "verify_grid_exact" "half_sum_distribution ." "verify_bounds_and_noise ." "verify_statistics ." "verify_noisy_certificate" \
  "verify_exact_passes" "exploratory_run ." "selected_circuits ." "selected_detail ." | xargs -P "$W" -I{} bash -c 'run {}'
run verify_states .; run total_copies .; run rerun_sample . "$W"      # these use several processes themselves
if [ -s "$LOG" ]; then echo "failed: $(xargs <"$LOG")"; exit 1; fi; echo "all checks completed"
