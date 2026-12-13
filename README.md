# HMR-Net: Hierarchical Modular Routing for Cross-Domain Object Detection in Aerial Images


## Installation

Tested with Python 3.11, PyTorch 2.1.2 and torchvision 0.16 (CUDA 12.1).

```bash
conda create -n hmrnet python=3.11 -y
conda activate hmrnet
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Data preparation

All benchmarks are converted to COCO json with horizontal boxes. DOTA and xView are cut into 800x800 tiles:
training tiles overlap (stride 600), test tiles do not overlap. DIOR and NWPU keep their images and are
resized/padded to 800x800 by the model.

```bash
# DIOR (uses ImageSets/Main/{train,val,test}.txt)
python tools/convert_dior.py --root data/DIOR --out-dir data/coco
python tools/make_dior_seen.py            

# DOTA-v1.0 (train split for training, val split for testing)
python tools/convert_dota.py --root data/DOTA/train --out-dir data/coco --name dota_train_ov --stride 600
python tools/convert_dota.py --root data/DOTA/val   --out-dir data/coco --name dota_val --keep-empty

# xView (labelled training images split 80/20 at image level; the split is saved to xview_split.json)
python tools/convert_xview.py --images data/xView/train_images --geojson data/xView/xView_train.geojson \
    --out-dir data/coco --test-ratio 0.2
python tools/convert_xview.py --images data/xView/train_images --geojson data/xView/xView_train.geojson \
    --out-dir data/coco --test-ratio 0.2 --stride 600 --suffix _ov --splits train

# NWPU VHR-10 (split saved to nwpu_split.json)
python tools/convert_nwpu.py --root data/NWPU-VHR-10 --out-dir data/coco --test-ratio 0.3 --with-negatives

# CLIP text embeddings of all class names (used by the CEM)
python tools/encode_prompts.py --config configs/hmrnet_final.yaml
```

## Training

One model is trained jointly on all four datasets. Final setting (`configs/hmrnet_final.yaml`):


Dataset embeddings are initialised from average-pooled backbone features when stage 2 starts.

```bash
# DOTA, xView and NWPU results
python tools/train.py --config configs/hmrnet_final.yaml

# DIOR result: same setting, DIOR trained on the seen-class images of the predefined seen/unseen split
python tools/train.py --config configs/hmrnet_final_dior.yaml

# resume
python tools/train.py --config configs/hmrnet_final.yaml --resume work_dirs/hmrnet_final/last.pth
```

Multi-GPU training is supported with `torchrun --nproc_per_node N tools/train.py ...`; keep the total batch
size at 8 (`--batch-size-per-gpu`).

## Evaluation

```bash
bash scripts/eval_final.sh configs/hmrnet_final.yaml      work_dirs/hmrnet_final/final.pth
bash scripts/eval_final.sh configs/hmrnet_final_dior.yaml work_dirs/hmrnet_final_dior/final.pth
```

Protocol: COCO AP (AP, AP50, AP75, APS < 32x32, APM 32-64, APL > 64 pixels) with up to 300 detections per
image; horizontal-flip test-time augmentation on all datasets, plus zoom test-time augmentation (3x3
overlapping 400x400 crops of each tile) on DOTA and xView. DOTA objects marked *difficult* are ignored and
empty validation tiles are excluded. The DIOR number is taken from the `hmrnet_final_dior` model and the
DOTA, xView and NWPU numbers from the `hmrnet_final` model.


## Inference with text prompts

```bash
python tools/infer.py --config configs/zsd_dior.yaml --checkpoint work_dirs/zsd_dior/final.pth \
    --dataset DIOR --images demo/images/nwpu_277.jpg --prompts "windmill, solar panel"
```

Prompts that are not in the cached bank are encoded with the frozen CLIP text encoder.


## Acknowledgements

We acknowledge torchvision, DETR, and CLIP for their open-source implementations.

