#!/usr/bin/env bash
# Experiment K, derived rows (K5-K9).  Weight tuning uses val/CROHME2016_test[:300] only; evaluation uses the dev subset.
# BASE_T = tuned time-contiguous system, BASE_S = tuned spatial system (both produced by tune.py below).
set -euo pipefail
cd "$(dirname "$0")/../experiments/v02"
if [ "${SKIP_TUNE:-0}" != 1 ]; then
  for b in K4dw K4w K2dw K2d; do python tune.py "$b" "${b}_t"; done
  python exp_k.py eval --systems K4dw_t K4w_t K2dw_t K2d_t
fi
# chosen on the dev subset: best time-contiguous system and best spatial system (see docs/v02_findings.md)
BASE_T=${BASE_T:-K2dw_t}; BASE_S=${BASE_S:-K4d}
for B in $BASE_T $BASE_S; do
  python exp_k.py derive "K5_${B}_k1"  --from "$B" --set search.top_k=1
  python exp_k.py derive "K5_${B}_k10" --from "$B" --set search.top_k=10
  python exp_k.py derive "K5_${B}_k30" --from "$B" --set search.top_k=30 search.beam=48
  python exp_k.py derive "K6_${B}"     --from "$B" --set forced_moves=8
  python exp_k.py derive "K7_${B}"     --from "K6_${B}" --set "inverse=('equal','frac')"
  python exp_k.py derive "K7inv_${B}"  --from "$B" --set "inverse=('equal','frac')"
  python exp_k.py derive "K8_${B}"     --from "K7_${B}" --set w_rec=1.0
  python exp_k.py derive "K9_${B}_T1"  --from "K5_${B}_k10" --set marginal_T=1.0
  python exp_k.py derive "K9_${B}_T2"  --from "K5_${B}_k10" --set marginal_T=2.0
  python exp_k.py recon --from "$B"
done
python inverse_report.py "$BASE_T:K6_$BASE_T" "$BASE_T:K7inv_$BASE_T" "$BASE_T:K7_$BASE_T" "$BASE_S:K6_$BASE_S" "$BASE_S:K7inv_$BASE_S" "$BASE_S:K7_$BASE_S"
