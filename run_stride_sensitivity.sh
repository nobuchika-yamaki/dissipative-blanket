#!/bin/zsh
# run_stride_sensitivity.sh
#
# Sensory-history stride sensitivity analysis for the dissipative blanket model.
#
# Default:
#   baseline-only stride sensitivity
#   1 scenario × 9 delays × 3 strides × 100 seeds = 2700 jobs
#
# Optional:
#   --full
#   19 scenarios × 9 delays × 3 strides × 100 seeds = 51300 jobs
#
# Usage:
#   zsh ~/Downloads/run_stride_sensitivity.sh
#
# Full run:
#   zsh ~/Downloads/run_stride_sensitivity.sh --full
#
# Resume:
#   rerun exactly the same command. Completed jobs are skipped.
#
# Finalize only:
#   zsh ~/Downloads/run_stride_sensitivity.sh --finalize-only
#
# Options:
#   --workers N
#   --full
#   --finalize-only
#   --reset
#   --no-figures

set -u

MODE="baseline"
WORKERS=4
FINALIZE_ONLY=0
RESET=0
NO_FIGURES=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --workers)
      WORKERS="$2"
      shift 2
      ;;
    --full)
      MODE="full"
      shift
      ;;
    --baseline-only)
      MODE="baseline"
      shift
      ;;
    --finalize-only)
      FINALIZE_ONLY=1
      shift
      ;;
    --reset)
      RESET=1
      shift
      ;;
    --no-figures)
      NO_FIGURES=1
      shift
      ;;
    *)
      echo "[error] Unknown option: $1"
      exit 1
      ;;
  esac
done

SCRIPT=$(find "$HOME/Downloads" -maxdepth 1 -name "dissipative_blanket_resumable_parallel*.py" | sort | head -n 1)

if [[ -z "$SCRIPT" ]]; then
  echo "[error] Cannot find dissipative_blanket_resumable_parallel*.py in ~/Downloads"
  echo "        Download dissipative_blanket_resumable_parallel.py first."
  exit 1
fi

if [[ "$MODE" == "baseline" ]]; then
  OUTDIR="$HOME/Desktop/dissipative_blanket_stride_baseline_results"
  LOG="$HOME/Desktop/dissipative_blanket_stride_baseline_terminal.log"
  EXPECTED_JOBS=2700
  MODE_ARGS=(--baseline-only)
else
  OUTDIR="$HOME/Desktop/dissipative_blanket_stride_full_results"
  LOG="$HOME/Desktop/dissipative_blanket_stride_full_terminal.log"
  EXPECTED_JOBS=51300
  MODE_ARGS=()
fi

COMMON_ARGS=(
  --outdir "$OUTDIR"
  --n-seeds 100
  --n-surrogates 1000
  --n-boot 5000
  --stride-times 0.05,0.10,0.20
  --workers "$WORKERS"
)

if [[ "$FINALIZE_ONLY" -eq 1 ]]; then
  COMMON_ARGS+=(--finalize-only)
fi

if [[ "$RESET" -eq 1 ]]; then
  COMMON_ARGS+=(--reset)
fi

if [[ "$NO_FIGURES" -eq 1 ]]; then
  COMMON_ARGS+=(--no-figures)
fi

echo "============================================================"
echo "[stride] Sensory-history stride sensitivity analysis"
echo "============================================================"
echo "[mode]       $MODE"
echo "[script]     $SCRIPT"
echo "[outdir]     $OUTDIR"
echo "[log]        $LOG"
echo "[workers]    $WORKERS"
echo "[strides]    0.05, 0.10, 0.20"
echo "[expected]   $EXPECTED_JOBS jobs"
echo "[resume]     enabled by partials/done/*.done"
echo "============================================================"

mkdir -p "$OUTDIR"
mkdir -p "$(dirname "$LOG")"

DONE_DIR="$OUTDIR/partials/done"
ERROR_DIR="$OUTDIR/partials/error"

if [[ -d "$DONE_DIR" ]]; then
  DONE_BEFORE=$(ls "$DONE_DIR" 2>/dev/null | wc -l | tr -d ' ')
else
  DONE_BEFORE=0
fi

if [[ -d "$ERROR_DIR" ]]; then
  ERR_BEFORE=$(ls "$ERROR_DIR" 2>/dev/null | wc -l | tr -d ' ')
else
  ERR_BEFORE=0
fi

echo "[before] done jobs:  $DONE_BEFORE / $EXPECTED_JOBS"
echo "[before] errors:     $ERR_BEFORE"
echo "[before] time:       $(date)"
echo "============================================================"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python3 -u "$SCRIPT"   "${COMMON_ARGS[@]}"   "${MODE_ARGS[@]}"   2>&1 | tee -a "$LOG"

STATUS=${pipestatus[1]}

echo "============================================================"
echo "[after] command exit status: $STATUS"
echo "[after] time: $(date)"

if [[ -d "$DONE_DIR" ]]; then
  DONE_AFTER=$(ls "$DONE_DIR" 2>/dev/null | wc -l | tr -d ' ')
else
  DONE_AFTER=0
fi

if [[ -d "$ERROR_DIR" ]]; then
  ERR_AFTER=$(ls "$ERROR_DIR" 2>/dev/null | wc -l | tr -d ' ')
else
  ERR_AFTER=0
fi

echo "[after] done jobs: $DONE_AFTER / $EXPECTED_JOBS"
echo "[after] errors:    $ERR_AFTER"

if [[ "$DONE_AFTER" -eq "$EXPECTED_JOBS" ]]; then
  echo "[status] COMPLETE"
  echo "[outputs]"
  echo "  $OUTDIR/aggregate_by_tau.csv"
  echo "  $OUTDIR/history_curve_aggregate.csv"
  echo "  $OUTDIR/robustness_summary.csv"
  echo "  $OUTDIR/analysis_report.md"
else
  echo "[status] INCOMPLETE"
  echo "[resume] Rerun the same command:"
  if [[ "$MODE" == "baseline" ]]; then
    echo "  zsh ~/Downloads/run_stride_sensitivity.sh --workers $WORKERS"
  else
    echo "  zsh ~/Downloads/run_stride_sensitivity.sh --full --workers $WORKERS"
  fi
fi

if [[ "$ERR_AFTER" -gt 0 ]]; then
  echo "[warning] Error files exist:"
  echo "  $ERROR_DIR"
  echo "Check:"
  echo "  ls -lt \"$ERROR_DIR\" | head"
fi

echo "============================================================"

exit "$STATUS"
