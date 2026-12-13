#!/bin/bash
# Per-dataset evaluation
# usage: bash scripts/eval_final.sh CONFIG CHECKPOINT

set -e
CFG=$1; CK=$2
W=$(python -c "import sys; sys.path.insert(0, '.'); from hmrnet.utils import load_config; print(load_config('$CFG')['work_dir'])")
mkdir -p "$W"
python tools/test.py --config "$CFG" --checkpoint "$CK" --datasets DIOR NWPU --tta flip --max-dets 300 \
    --out "$W/eval_dior_nwpu.json"
python tools/test.py --config "$CFG" --checkpoint "$CK" --datasets DOTA xView --tta zoom flip --max-dets 300 \
    --out "$W/eval_dota_xview.json"
python tools/diagnose.py --config "$CFG" --checkpoint "$CK" --datasets DOTA --max-dets 300 \
    --out "$W/dota_diag.json"
