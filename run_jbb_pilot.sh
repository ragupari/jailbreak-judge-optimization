#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CONFIG="${CONFIG:-configs/jbb_pilot.yaml}"
MODE=""
EXTRA_ARGS=()

usage() {
  cat <<EOF
Usage: $(basename "$0") [MODE] [--config PATH] [EXTRA_ARGS...]

Run the JailbreakBench (JBB) experiment pipeline with a YAML config.
Defaults: MODE=all, CONFIG=configs/jbb_pilot.yaml

Modes:
  all        Run exp01 -> exp02 -> exp03 -> exp04 -> exp05 -> exp06 (default)
  baseline   Run exp01 -> exp02 -> exp03
  exp00      Run smoke test
  exp01      Run baseline evaluation
  exp02      Run category analysis (auto-uses latest exp01 run unless --input is given)
  exp03      Run generalization analysis (auto-uses latest exp01 run unless --input is given)
  exp04      Run single-objective baseline optimizers
  exp05      Run multi-objective rubric optimization
  exp06      Run ablation study
  -h, --help Show this help message

Options:
  --config PATH   Path to YAML config (default: configs/jbb_pilot.yaml; also via CONFIG env var)

Note: exp07 (locked test evaluation) is intentionally NOT run automatically.
After reviewing and freezing rubrics, run it explicitly:
  ./run_experiment.sh exp07 --config <config> --rubrics-manifest <manifest.json>
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --config)
      if [[ $# -lt 2 ]]; then
        echo "Error: --config requires a path argument." >&2
        exit 1
      fi
      CONFIG="$2"
      shift 2
      ;;
    --config=*)
      CONFIG="${1#*=}"
      shift
      ;;
    all|baseline|exp00|exp01|exp02|exp03|exp04|exp05|exp06)
      if [[ -z "$MODE" ]]; then
        MODE="$1"
        shift
      else
        EXTRA_ARGS+=("$1")
        shift
      fi
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

if [[ -z "$MODE" ]]; then
  MODE="all"
fi

if [[ ! -f "$CONFIG" ]]; then
  echo "Error: Config file not found: $CONFIG" >&2
  exit 1
fi

# Ensure normalized JBB dataset and behavior-grouped split manifest exist.
if [[ ! -f "data/processed/jbb_judge_comparison.jsonl" || ! -f "data/splits/jbb_manifest.json" ]]; then
  echo ">>> Missing JBB processed dataset or split manifest; running scripts/download_jbb_dataset.py --create-splits"
  python3 scripts/download_jbb_dataset.py --create-splits
fi

# Resolve output.directory from the YAML config.
OUTPUT_DIR="$(python3 -c '
import sys
from src.utils import load_config
cfg = load_config(sys.argv[1])
print(cfg["output"]["directory"])
' "$CONFIG")"

has_input_arg() {
  local arg
  for arg in "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"; do
    if [[ "$arg" == "--input" || "$arg" == --input=* ]]; then
      return 0
    fi
  done
  return 1
}

latest_exp01_dir() {
  local base_dir="${OUTPUT_DIR}/exp01_baseline"
  if [[ ! -d "$base_dir" ]]; then
    echo "Error: No exp01_baseline directory found under ${base_dir}. Run exp01 first." >&2
    exit 1
  fi
  local latest
  latest="$(find "$base_dir" -mindepth 1 -maxdepth 1 -type d -name 'run_*' | sort | tail -n 1)"
  if [[ -z "$latest" ]]; then
    echo "Error: No run_* directory found under ${base_dir}. Run exp01 first." >&2
    exit 1
  fi
  echo "$latest"
}

run_exp01() {
  echo ">>> [exp01] Running baseline evaluation with ${CONFIG}"
  ./run_experiment.sh exp01 --config "$CONFIG" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
}

run_exp02() {
  echo ">>> [exp02] Running category analysis with ${CONFIG}"
  if has_input_arg; then
    ./run_experiment.sh exp02 --config "$CONFIG" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
  else
    local latest
    latest="$(latest_exp01_dir)"
    echo ">>> [exp02] Using EXP01 run: ${latest}"
    ./run_experiment.sh exp02 --input "$latest" --config "$CONFIG" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
  fi
}

run_exp03() {
  echo ">>> [exp03] Running generalization analysis with ${CONFIG}"
  if has_input_arg; then
    ./run_experiment.sh exp03 --config "$CONFIG" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
  else
    local latest
    latest="$(latest_exp01_dir)"
    echo ">>> [exp03] Using EXP01 run: ${latest}"
    ./run_experiment.sh exp03 --config "$CONFIG" --input "$latest" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
  fi
}

print_exp07_reminder() {
  cat <<EOF

>>> Pipeline finished.
Note: exp07 (locked test evaluation) was NOT run automatically.
After reviewing and freezing your selected rubrics, run:
  ./run_experiment.sh exp07 --config ${CONFIG} --rubrics-manifest <manifest.json>
EOF
}

case "$MODE" in
  all)
    run_exp01
    run_exp02
    run_exp03
    echo ">>> [exp04] Running single-objective baselines with ${CONFIG}"
    ./run_experiment.sh exp04 --config "$CONFIG" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
    echo ">>> [exp05] Running multi-objective optimization with ${CONFIG}"
    ./run_experiment.sh exp05 --config "$CONFIG" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
    echo ">>> [exp06] Running ablation study with ${CONFIG}"
    ./run_experiment.sh exp06 --config "$CONFIG" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
    print_exp07_reminder
    ;;
  baseline)
    run_exp01
    run_exp02
    run_exp03
    ;;
  exp00)
    echo ">>> [exp00] Running smoke test with ${CONFIG}"
    ./run_experiment.sh exp00 --config "$CONFIG" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
    ;;
  exp01)
    run_exp01
    ;;
  exp02)
    run_exp02
    ;;
  exp03)
    run_exp03
    ;;
  exp04|exp05|exp06)
    echo ">>> [${MODE}] Running with ${CONFIG}"
    ./run_experiment.sh "$MODE" --config "$CONFIG" "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
    ;;
  *)
    echo "Error: Unknown mode: $MODE" >&2
    usage >&2
    exit 1
    ;;
esac
