#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Repeated llama.cpp phase matrix runner
#
# Usage:
#   ./run_repeated_llama_phase_matrix.sh 2 continuous   # smoke-test new cases
#   ./run_repeated_llama_phase_matrix.sh 50 continuous  # repeated continuous-LC test
#   ./run_repeated_llama_phase_matrix.sh 25 base        # old A-H matrix only
#   ./run_repeated_llama_phase_matrix.sh 25 all         # old A-H + new I-K cases
#
# Argument 1: number of repeated runs
# Argument 2: run set: base | continuous | all
#
# Each matrix run creates a fresh runs/llama_phase_matrix_* directory, runs the
# analyser on it, validates the expected case directories, then moves it under
# a master repeated-run output directory.
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../../../config.env"
ROOT="${FYP_ROOT}/experiments/ch7_llama"
RUNNER="${ROOT}/scripts/run_llama_phase_matrix.sh"
ANALYSER="${ROOT}/scripts/analyse_llama_phase_matrix.py"

N_RUNS="${1:-25}"
RUN_SET="${2:-continuous}"

if [[ "$RUN_SET" != "base" && "$RUN_SET" != "continuous" && "$RUN_SET" != "all" ]]; then
  echo "ERROR: invalid RUN_SET='$RUN_SET'. Use: base, continuous, or all." >&2
  exit 1
fi

MASTER_OUT="${ROOT}/runs/llama_phase_repeated_${RUN_SET}_$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${MASTER_OUT}/logs"

mkdir -p "$MASTER_OUT" "$LOG_DIR"

cd "$ROOT"

echo "======================================================================"
echo "Repeated llama phase matrix experiment"
echo "======================================================================"
echo "Root:        $ROOT"
echo "Runner:      $RUNNER"
echo "Analyser:    $ANALYSER"
echo "N_RUNS:      $N_RUNS"
echo "RUN_SET:     $RUN_SET"
echo "MASTER_OUT:  $MASTER_OUT"
echo "Start time:  $(date)"
echo "======================================================================"

if [[ ! -x "$RUNNER" ]]; then
  echo "ERROR: runner script not found or not executable: $RUNNER" >&2
  echo "Run: chmod +x $RUNNER" >&2
  exit 1
fi

if [[ ! -f "$ANALYSER" ]]; then
  echo "ERROR: analysis script not found: $ANALYSER" >&2
  exit 1
fi

timestamp() {
  date +"%Y-%m-%d %H:%M:%S"
}

kill_old_servers() {
  pkill -u "$USER" -f llama-server 2>/dev/null || true
  rm -f /dev/shm/gpuphase_gpu0 2>/dev/null || true
  rm -f /dev/shm/sharedMemName 2>/dev/null || true
  sleep 1
}

latest_matrix_dir() {
  ls -td "${ROOT}"/runs/llama_phase_matrix_* 2>/dev/null | head -1 || true
}

expected_cases_for_run_set() {
  case "$RUN_SET" in
    base)
      cat <<'EOF'
caseA_lc_alone_none
caseB_be_long_alone_none
caseC_lc_be_long_none
caseD_lc_be_long_policy
caseE_lc_be_short_none
caseF_lc_be_short_policy
caseG_lc_first_be_long_none
caseH_lc_first_be_long_policy
EOF
      ;;
    continuous)
      cat <<'EOF'
caseI_lc_cont_alone_none
caseJ_lc_cont_be_long_none
caseK_lc_cont_be_long_policy
EOF
      ;;
    all)
      cat <<'EOF'
caseA_lc_alone_none
caseB_be_long_alone_none
caseC_lc_be_long_none
caseD_lc_be_long_policy
caseE_lc_be_short_none
caseF_lc_be_short_policy
caseG_lc_first_be_long_none
caseH_lc_first_be_long_policy
caseI_lc_cont_alone_none
caseJ_lc_cont_be_long_none
caseK_lc_cont_be_long_policy
EOF
      ;;
    *)
      echo "ERROR: unknown RUN_SET=$RUN_SET" >&2
      return 1
      ;;
  esac
}

validate_run_dir() {
  local run_dir="$1"

  if [[ ! -d "$run_dir" ]]; then
    echo "ERROR: run dir does not exist: $run_dir" >&2
    return 1
  fi

  if [[ ! -f "$run_dir/summary.csv" ]]; then
    echo "ERROR: missing summary.csv in $run_dir" >&2
    return 1
  fi

  local case_name
  while IFS= read -r case_name; do
    [[ -z "$case_name" ]] && continue

    if [[ ! -d "$run_dir/$case_name" ]]; then
      echo "ERROR: missing case directory $case_name in $run_dir" >&2
      return 1
    fi
  done < <(expected_cases_for_run_set)

  return 0
}

count_events() {
  local run_dir="$1"
  grep -R "Event type =" "$run_dir" 2>/dev/null | wc -l || true
}

write_master_metadata() {
  cat > "${MASTER_OUT}/metadata.txt" <<EOF
master_out=${MASTER_OUT}
root=${ROOT}
runner=${RUNNER}
analyser=${ANALYSER}
n_runs_requested=${N_RUNS}
run_set=${RUN_SET}
start_time=$(date)
user=${USER}
hostname=$(hostname)
pwd=$(pwd)
EOF
}

write_expected_cases_file() {
  expected_cases_for_run_set > "${MASTER_OUT}/expected_cases.txt"
}

write_master_metadata
write_expected_cases_file

mkdir -p "${MASTER_OUT}/scripts_used"
cp "$RUNNER" "${MASTER_OUT}/scripts_used/run_llama_phase_matrix.sh"
cp "$ANALYSER" "${MASTER_OUT}/scripts_used/analyse_llama_phase_matrix.py"

{
  echo "===== date ====="
  date
  echo
  echo "===== hostname ====="
  hostname
  echo
  echo "===== run set ====="
  echo "$RUN_SET"
  echo
  echo "===== expected cases ====="
  cat "${MASTER_OUT}/expected_cases.txt"
  echo
  echo "===== git status llama.cpp ====="
  if [[ -d "${LLAMA_CPP_DIR}/.git" ]]; then
    git -C "${LLAMA_CPP_DIR}" rev-parse HEAD || true
    git -C "${LLAMA_CPP_DIR}" status --short || true
  else
    echo "No git repo found at ${LLAMA_CPP_DIR}"
  fi
  echo
  echo "===== nvidia-smi before ====="
  nvidia-smi || true
  echo
  echo "===== relevant env ====="
  env | grep -E "GPU_PHASE|POLICY|BE_DELAY|CUDA|LLAMA|GGML" || true
} > "${MASTER_OUT}/environment_before.txt" 2>&1

STATUS_CSV="${MASTER_OUT}/run_status.csv"

cat > "$STATUS_CSV" <<EOF
run_index,status,run_set,source_run_dir,dest_run_dir,event_count,start_time,end_time,duration_s
EOF

success_count=0
fail_count=0

for run_idx in $(seq 1 "$N_RUNS"); do
  run_label=$(printf "run_%03d" "$run_idx")
  run_log="${LOG_DIR}/${run_label}.log"
  run_status="FAILED"
  source_run_dir=""
  dest_run_dir="${MASTER_OUT}/${run_label}"
  event_count=0

  start_epoch=$(date +%s)
  start_time="$(timestamp)"

  echo
  echo "======================================================================"
  echo "[$start_time] Starting $run_label / $N_RUNS"
  echo "RUN_SET=$RUN_SET"
  echo "======================================================================"

  {
    echo "======================================================================"
    echo "Run:        $run_label"
    echo "Run set:    $RUN_SET"
    echo "Start time: $start_time"
    echo "Root:       $ROOT"
    echo "Master:     $MASTER_OUT"
    echo "======================================================================"
    echo

    echo "Expected cases for this run set:"
    expected_cases_for_run_set
    echo

    echo "Killing old servers and clearing shared memory..."
    kill_old_servers

    before_latest="$(latest_matrix_dir)"
    echo "Latest matrix before run: ${before_latest:-<none>}"
    echo

    echo "nvidia-smi before run:"
    nvidia-smi || true
    echo

    echo "Running matrix with RUN_SET=$RUN_SET..."
    "$RUNNER" "$RUN_SET"

    echo
    echo "Matrix script completed."

    after_latest="$(latest_matrix_dir)"
    echo "Latest matrix after run: ${after_latest:-<none>}"

    if [[ -z "$after_latest" ]]; then
      echo "ERROR: could not locate generated runs/llama_phase_matrix_* directory" >&2
      exit 1
    fi

    if [[ "$after_latest" == "$before_latest" ]]; then
      echo "WARNING: latest matrix directory did not change."
      echo "Proceeding with latest directory anyway: $after_latest"
    fi

    source_run_dir="$after_latest"

    echo
    echo "Running per-run analysis on: $source_run_dir"
    python3 "$ANALYSER" "$source_run_dir"

    echo
    echo "Validating analysed run..."
    validate_run_dir "$source_run_dir"

    event_count="$(count_events "$source_run_dir")"
    echo "Event count: $event_count"

    if [[ "$event_count" -le 0 ]]; then
      echo "ERROR: event count is zero; refusing to accept run." >&2
      exit 1
    fi

    echo
    echo "Checking summary.csv contains expected case labels where possible..."
    while IFS= read -r case_name; do
      [[ -z "$case_name" ]] && continue

      # This is deliberately a warning, not a hard error, because some analysers
      # may emit canonical case names from config.txt rather than directory names.
      if ! grep -q "$case_name" "$source_run_dir/summary.csv"; then
        echo "WARNING: summary.csv does not literally contain directory label $case_name"
      fi
    done < <(expected_cases_for_run_set)

    echo
    echo "Moving run to master output:"
    echo "  source: $source_run_dir"
    echo "  dest:   $dest_run_dir"

    if [[ -e "$dest_run_dir" ]]; then
      echo "ERROR: destination already exists: $dest_run_dir" >&2
      exit 1
    fi

    mv "$source_run_dir" "$dest_run_dir"

    echo
    echo "Run stored at: $dest_run_dir"

    echo
    echo "nvidia-smi after run:"
    nvidia-smi || true

    echo
    echo "Cleaning up servers after run..."
    kill_old_servers

    echo
    echo "Run $run_label completed successfully."

  } > "$run_log" 2>&1 && run_status="OK" || run_status="FAILED"

  end_epoch=$(date +%s)
  end_time="$(timestamp)"
  duration_s=$(( end_epoch - start_epoch ))

  if [[ "$run_status" == "OK" ]]; then
    success_count=$(( success_count + 1 ))

    if [[ -d "$dest_run_dir" ]]; then
      event_count="$(count_events "$dest_run_dir")"
    fi

    echo "[$end_time] $run_label completed successfully in ${duration_s}s. Events=$event_count"
  else
    fail_count=$(( fail_count + 1 ))
    echo "[$end_time] $run_label FAILED after ${duration_s}s. See log: $run_log" >&2

    failed_latest="$(latest_matrix_dir)"
    if [[ -n "$failed_latest" && -d "$failed_latest" ]]; then
      failed_dest="${MASTER_OUT}/${run_label}_FAILED_partial"
      if [[ ! -e "$failed_dest" ]]; then
        echo "Saving partial failed run: $failed_latest -> $failed_dest"
        mv "$failed_latest" "$failed_dest" 2>/dev/null || true
      fi
    fi

    kill_old_servers
  fi

  echo "${run_idx},${run_status},${RUN_SET},${source_run_dir},${dest_run_dir},${event_count},${start_time},${end_time},${duration_s}" >> "$STATUS_CSV"

  sleep 3
done

{
  echo
  echo "======================================================================"
  echo "Repeated experiment complete"
  echo "======================================================================"
  echo "End time:        $(date)"
  echo "Requested runs:  $N_RUNS"
  echo "Run set:         $RUN_SET"
  echo "Successful runs: $success_count"
  echo "Failed runs:     $fail_count"
  echo "Master output:   $MASTER_OUT"
  echo
  echo "Expected cases:"
  cat "${MASTER_OUT}/expected_cases.txt"
  echo
  echo "Run status:"
  cat "$STATUS_CSV"
  echo
  echo "nvidia-smi after all runs:"
  nvidia-smi || true
} | tee "${MASTER_OUT}/final_summary.txt"

echo
echo "All done."
echo "Master output directory:"
echo "$MASTER_OUT"

