#!/usr/bin/env bash
# GeoComp v0.2 experiment driver.  Usage: bash scripts/run_v02.sh {baseline|audit|H|I|J|K|L|M|test|cases|figures|report|tests|all}
# Requires the CROHME 2023 data (scripts/prepare_crohme.sh) and the v0.1 model (scripts/train.py -> results/model.pkl).
# All steps are cached / resumable: features, classifiers and systems live in results/cache/ (delete to recompute).
set -euo pipefail
cd "$(dirname "$0")/../experiments/v02"
mkdir -p ../../results/v02/logs
H_SYSTEMS=${H_SYSTEMS:-"K2dw_t K7_K4d K4"}   # v0.2 systems chosen on the development set (see docs/v02_findings.md)
step() {
  case "$1" in
    baseline) python exp_baseline.py ;;
    audit)    python make_scales.py && python audit_features.py ;;
    H)        python make_scales.py && python exp_h.py --system v01
              for s in $H_SYSTEMS; do python exp_h.py --system "$s" --variants quick; done ;;
    I)        python exp_i.py ;;
    J)        python build_features.py && python exp_j.py ;;
    K)        python build_features.py && python build_systems.py
              python exp_k.py base --systems K0 K0r K1 K2 K2d K3 K4 K4d K1w K2w K2dw K3w K4w K4dw
              bash ../../scripts/run_v02_k_derived.sh
              python exp_k.py summary ;;
    test)     # single held-out run, only after every decision has been fixed on the dev subset
              python exp_k.py eval --subset CROHME2023_test --systems K0 K2dw_t K5_K2dw_t_k10 K4d K7_K4d K4
              python exp_k.py summary --subset CROHME2023_test ;;
    cases)    python cases.py K7_K4d K4d K7_K4d ;;
    L)        python exp_l.py ;;
    M)        python exp_m.py ;;
    figures)  python make_figures.py K2dw_t K7_K4d K4 ;;
    report)   python make_report.py ;;
    tests)    (cd ../.. && python -m pytest tests -q) ;;
    all)      for s in baseline audit I J K H L M test cases figures report; do step "$s"; done ;;
    *) echo "unknown step $1"; exit 1 ;;
  esac
}
step "${1:-all}"
