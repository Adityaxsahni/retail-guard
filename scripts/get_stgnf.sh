#!/usr/bin/env bash
# Fetch STG-NF (ICCV 2023, https://github.com/orhir/STG-NF) with its pretrained checkpoints into third_party/.
# Licence: CC BY-NC 4.0 (non-commercial). It is not copied into this repository.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party
if [ ! -d third_party/STG-NF ]; then
  git clone --depth 1 https://github.com/orhir/STG-NF.git third_party/STG-NF
fi
ls third_party/STG-NF/checkpoints
