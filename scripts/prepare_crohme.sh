#!/usr/bin/env bash
# Download CROHME 2023 (Zenodo record 8428035, ~1.8 GB) and unpack it.
set -euo pipefail
ROOT="${1:-data/crohme23}"
mkdir -p "$ROOT"
URL="https://zenodo.org/records/8428035/files/CROHME23.zip?download=1"
if [ ! -d "$ROOT/TC11_CROHME23" ]; then
  curl -L --fail --retry 4 -o "$ROOT/CROHME23.zip" "$URL"
  unzip -q "$ROOT/CROHME23.zip" -d "$ROOT"
  rm "$ROOT/CROHME23.zip"
fi
echo "CROHME 2023 ready at $ROOT/TC11_CROHME23  (set data_root in configs/crohme.yaml or CROHME23_ROOT)"
