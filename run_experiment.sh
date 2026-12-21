#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 {exp00|exp01|exp02|exp03|exp04|exp05|exp06|exp07|test|analysis} [args...]"
  exit 1
fi

TARGET="$1"
shift

case "$TARGET" in
  exp00) python3 -m experiments.exp00_smoke_test "$@" ;;
  exp01) python3 -m experiments.exp01_baseline "$@" ;;
  exp02) python3 -m experiments.exp02_category_analysis "$@" ;;
  exp03) python3 -m experiments.exp03_generalization "$@" ;;
  exp04) python3 -m experiments.exp04_single_objective "$@" ;;
  exp05) python3 -m experiments.exp05_multi_objective "$@" ;;
  exp06) python3 -m experiments.exp06_ablation "$@" ;;
  exp07) python3 -m experiments.exp07_final_evaluation "$@" ;;
  test) pytest -v "$@" ;;
  analysis)
    if [[ $# -lt 1 ]]; then
      echo "Usage: $0 analysis {statistical_analysis|generate_tables|generate_figures} [args...]"
      exit 1
    fi
    SUB="$1"
    shift
    python3 -m "analysis.${SUB}" "$@"
    ;;
  *)
    echo "Unknown target: ${TARGET}"
    echo "Valid targets: exp00 exp01 exp02 exp03 exp04 exp05 exp06 exp07 test analysis"
    exit 1
    ;;
esac
