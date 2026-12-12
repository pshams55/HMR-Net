#!/bin/bash
# Per-dataset evaluation protocol used for the reported results.
#   usage: bash scripts/eval_final.sh CONFIG CHECKPOINT
# - DIOR, NWPU : horizontal-flip test-time augmentation
# - DOTA, xView: flip + zoom test-time augmentation (3x3 overlapping 400x400 crops of each 800x800 tile)
# - COCO AP with up to 300 detections per image (all datasets)
# - DOTA additionally scored with "difficult" objects ignored and empty validation tiles excluded
#   (key "fz@300_difficult_ignored_nonempty" in dota_diag.json; this is the reported DOTA number)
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
