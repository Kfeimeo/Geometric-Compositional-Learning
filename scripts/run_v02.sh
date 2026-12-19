#!/usr/bin/env bash
# GeoComp v0.2 experiment driver.  Usage: bash scripts/run_v02.sh {baseline|audit|H|I|J|K|L|M|all|figures|report|tests}
# Requires the CROHME 2023 data (scripts/prepare_crohme.sh) and the v0.1 model (scripts/train.py -> results/model.pkl).
# All steps are cached / resumable: features, classifiers and systems live in results/cache/ (delete to recompute).
set -euo pipefail
cd "$(dirname "$0")/../experiments/v02"
mkdir -p ../../results/v02/logs
K_BEST=${K_BEST:-K2dw}     # base system chosen on the development set (see docs/v02_findings.md)
step() {
  case "$1" in
    baseline) python exp_baseline.py ;;
    audit)    python make_scales.py && python audit_features.py ;;
    H)        python make_scales.py && python exp_h.py --system v01
              for s in $K_BEST K4w; do python exp_h.py --system "$s" --variants quick; done ;;
    I)        python exp_i.py ;;
    J)        python build_features.py && python exp_j.py ;;
    K)        python build_features.py && python build_systems.py
              python exp_k.py base
              bash ../../scripts/run_v02_k_derived.sh
              python exp_k.py summary ;;
    L)        python exp_l.py ;;
    M)        python exp_m.py ;;
    figures)  python make_figures.py ;;
    report)   python make_report.py ;;
    tests)    (cd ../.. && python -m pytest tests -q) ;;
    all)      for s in baseline audit I J K H L M figures report; do step "$s"; done ;;
    *) echo "unknown step $1"; exit 1 ;;
  esac
}
step "${1:-all}"
