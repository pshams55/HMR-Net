"""Diagnostics for DOTA / xView: how much do test-time zoom, flip, the 100-detection cap,
DOTA 'difficult' objects and empty tiles change the score of a trained checkpoint?

Inference variants (the model input is always resized to model.input_size, e.g. 800):
  full  - the 800x800 tile as is (standard)
  flip  - full + horizontally flipped tile
  zoom  - full + 3x3 overlapping 400x400 sub-crops (stride 200), each upscaled 2x by the detector
  fz    - full + flip + zoom
Detections of all passes are merged with class-wise NMS and the top --keep are kept per tile.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
from torchvision.ops import batched_nms

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hmrnet.data import build_dataset  # noqa: E402
from hmrnet.data.datasets import dataset_index  # noqa: E402
from hmrnet.engine import build_model_and_labels  # noqa: E402
from hmrnet.engine.evaluator import _coco_gt, _cocoeval, _mean_valid  # noqa: E402
from hmrnet.utils import load_config  # noqa: E402

VARIANTS = ["full", "flip", "zoom", "fz"]


def crops(size, crop, stride):
    o = list(range(0, size - crop + 1, stride))
    if o[-1] != size - crop:
        o.append(size - crop)
    return o


@torch.no_grad()
def run(model, img, ds_id, zoom_crop, zoom_stride, edge, tta=True):
    """Returns dict pass-name -> (boxes, scores, labels) in tile coordinates."""
    H, W = img.shape[-2:]
    ims, meta = [img, img.flip(-1)], [("full", 0, 0, False), ("flip", 0, 0, True)]
    if not tta:
        ims, meta = [img], [("full", 0, 0, False)]
    for y0 in (crops(H, zoom_crop, zoom_stride) if tta else []):
        for x0 in crops(W, zoom_crop, zoom_stride):
            ims.append(img[:, y0:y0 + zoom_crop, x0:x0 + zoom_crop])
            meta.append(("zoom", x0, y0, False))
    out = {"full": [], "flip": [], "zoom": []}
    for i in range(0, len(ims), 6):
        dets = model(ims[i:i + 6], dataset_ids=torch.full((len(ims[i:i + 6]),), ds_id, device=img.device))
        for d, (name, x0, y0, flipped) in zip(dets, meta[i:i + 6]):
            b, s, l = d["boxes"], d["scores"], d["labels"]
            if flipped:
                b = torch.stack([W - b[:, 2], b[:, 1], W - b[:, 0], b[:, 3]], -1)
            if name == "zoom":
                c = zoom_crop
                # drop boxes cut by an inner crop border; an overlapping crop or the full pass has them
                cut = ((b[:, 0] < edge) & (x0 > 0)) | ((b[:, 1] < edge) & (y0 > 0)) | \
                      ((b[:, 2] > c - edge) & (x0 + c < W)) | ((b[:, 3] > c - edge) & (y0 + c < H))
                b, s, l = b[~cut], s[~cut], l[~cut]
                b = b + torch.tensor([x0, y0, x0, y0], device=b.device, dtype=b.dtype)
            out[name].append((b, s, l))
    return {k: [torch.cat(x) for x in zip(*v)] for k, v in out.items() if v}


def merge(parts, keep, nms):
    b = torch.cat([p[0] for p in parts])
    s = torch.cat([p[1] for p in parts])
    l = torch.cat([p[2] for p in parts])
    k = batched_nms(b, s, l, nms)[:keep]
    return b[k], s[k], l[k]


def dota_difficult(dota_root, tile=800, min_visible=0.5):
    """file_name stem_x0_y0 -> list of clipped difficult boxes (same rules as tools/convert_dota.py)."""
    from hmrnet.data.coco_writer import clip_box_to_tile
    out = {}
    for f in glob.glob(os.path.join(dota_root, "labelTxt*", "*.txt")):
        stem = os.path.splitext(os.path.basename(f))[0]
        boxes = []
        for line in open(f, encoding="utf-8"):
            p = line.split()
            if len(p) >= 10 and p[9] == "1":
                xs, ys = [float(v) for v in p[0:8:2]], [float(v) for v in p[1:8:2]]
                boxes.append((min(xs), min(ys), max(xs), max(ys)))
        out[stem] = boxes
    return out, clip_box_to_tile, tile, min_visible


def metrics(gt, results, max_dets):
    ev = _cocoeval(gt, results, max_dets=max_dets)
    p = ev.eval["precision"]
    r = ev.eval["recall"]
    m = len(max_dets) - 1
    out = {"AP": _mean_valid(p[:, :, :, 0, m]), "AP50": _mean_valid(p[0, :, :, 0, m]),
           "AP75": _mean_valid(p[5, :, :, 0, m]), "APS": _mean_valid(p[:, :, :, 1, m]),
           "APM": _mean_valid(p[:, :, :, 2, m]), "APL": _mean_valid(p[:, :, :, 3, m])}
    out["Avg"] = float(np.mean(list(out.values())))
    out["AR"] = _mean_valid(r[:, :, 0, m])
    return out, ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--datasets", nargs="*", default=["xView", "DOTA"])
    ap.add_argument("--stage", type=int, default=3)
    ap.add_argument("--max-images", type=int, default=0, help="0 = all test tiles")
    ap.add_argument("--keep", type=int, default=300)
    ap.add_argument("--zoom-crop", type=int, default=400)
    ap.add_argument("--zoom-stride", type=int, default=200)
    ap.add_argument("--edge", type=float, default=3.0)
    ap.add_argument("--dota-val-root", default="data/DOTA/val")
    ap.add_argument("--no-tta", action="store_true", help="plain pass only (fast)")
    ap.add_argument("--max-dets", type=int, default=100,
                    help="COCOeval detections per image for the protocol variants (non-empty, difficult ignored)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda")
    model, label_space, head, _ = build_model_and_labels(cfg)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu")["model"])
    model.set_stage(args.stage)
    model.detector.roi_heads.detections_per_img = args.keep
    model.to(device).eval()
    nms = cfg["model"].get("nms_thresh", 0.5)

    variants = ["full"] if args.no_tta else VARIANTS
    report = {}
    for name in args.datasets:
        ds = build_dataset(cfg, label_space, name, "test")
        idx = dataset_index(cfg, name)
        valid = torch.tensor(sorted(set(label_space.dataset_maps[name].values())))
        n = len(ds) if not args.max_images else min(args.max_images, len(ds))
        res = {v: [] for v in variants}
        for i in range(n):
            img = ds.load_image(i).to(device)
            iid = int(ds.images[i]["id"])
            with torch.autocast("cuda"):
                passes = run(model, img, idx, args.zoom_crop, args.zoom_stride, args.edge, not args.no_tta)
            for k in passes:
                b, s, l = passes[k]
                l = head.decode(l.cpu()).to(device)
                ok = torch.isin(l, valid.to(device))
                passes[k] = (b[ok].float(), s[ok].float(), l[ok])
            combos = {"full": ["full"], "flip": ["full", "flip"], "zoom": ["full", "zoom"],
                      "fz": ["full", "flip", "zoom"]}
            for v, ks in combos.items():
                if v not in res:
                    continue
                b, s, l = merge([passes[k] for k in ks], args.keep, nms)
                for bb, ss, ll in zip(b.tolist(), s.tolist(), l.tolist()):
                    res[v].append({"image_id": iid, "category_id": int(ll), "score": float(ss),
                                   "bbox": [bb[0], bb[1], bb[2] - bb[0], bb[3] - bb[1]]})
            if (i + 1) % 500 == 0:
                print(f"{name}: {i + 1}/{n} tiles", flush=True)

        sub = ds
        if n < len(ds):
            class Sub:
                pass
            sub = Sub()
            sub.images, sub.anns, sub.label_map = ds.images[:n], ds.anns, ds.label_map
        gt = _coco_gt(sub)
        rep = {}
        for v in variants:
            for md in [(1, 10, 100), (1, 100, 300)]:
                m, ev = metrics(gt, res[v], md)
                rep[f"{v}@{md[-1]}"] = m
                print(f"{name} {v:5s} maxDets {md[-1]:4d}: " + " ".join(f"{k}={x:.2f}" for k, x in m.items()),
                      flush=True)
                if v == "full" and md[-1] == 100:
                    p = ev.eval["precision"]
                    per = {}
                    for ci, c in enumerate(ev.params.catIds):
                        x = p[:, :, ci, 0, -1]
                        per[label_space.names[c - 1] if hasattr(label_space, "names") else c] = \
                            float(x[x > -1].mean() * 100) if (x > -1).any() else -1
                    rep["per_class_full@100"] = per

        # protocol variants (diagnostic only)
        md = (1, 10, args.max_dets)
        K = args.max_dets
        nonempty = {im["id"] for im in gt["images"] if any(a["image_id"] == im["id"] for a in gt["annotations"])}
        if len(nonempty) < len(gt["images"]):
            g2 = dict(gt, images=[im for im in gt["images"] if im["id"] in nonempty])
            for v in [x for x in ["full", "zoom", "fz"] if x in res]:
                m, _ = metrics(g2, [r for r in res[v] if r["image_id"] in nonempty], md)
                rep[f"{v}@{K}_nonempty"] = m
                print(f"{name} {v:5s} non-empty tiles only: " + " ".join(f"{k}={x:.2f}" for k, x in m.items()))
        if name == "DOTA" and os.path.isdir(args.dota_val_root):
            diff, clip, tile, mv = dota_difficult(args.dota_val_root)
            g3 = json.loads(json.dumps(gt))
            n_diff = 0
            files = {im["id"]: im["file_name"] for im in ds.images}
            for a in g3["annotations"]:
                stem, x0, y0 = os.path.splitext(os.path.basename(files[a["image_id"]]))[0].rsplit("_", 2)
                x0, y0 = int(x0), int(y0)
                for d in diff.get(stem, []):
                    c = clip(d, x0, y0, tile, mv)
                    if c and np.allclose([c[0], c[1], c[2] - c[0], c[3] - c[1]], a["bbox"], atol=0.01):
                        a["iscrowd"] = 1
                        n_diff += 1
                        break
            print(f"DOTA: {n_diff} test boxes marked difficult (ignored)")
            for v in [x for x in ["full", "zoom", "fz"] if x in res]:
                m, _ = metrics(g3, res[v], md)
                rep[f"{v}@{K}_difficult_ignored"] = m
                print(f"{name} {v:5s} difficult ignored: " + " ".join(f"{k}={x:.2f}" for k, x in m.items()))
            if len(nonempty) < len(gt["images"]):
                g4 = dict(g3, images=[im for im in g3["images"] if im["id"] in nonempty])
                for v in [x for x in ["full", "zoom", "fz"] if x in res]:
                    m, _ = metrics(g4, [r for r in res[v] if r["image_id"] in nonempty], md)
                    rep[f"{v}@{K}_difficult_ignored_nonempty"] = m
                    print(f"{name} {v:5s} difficult ignored + non-empty: "
                          + " ".join(f"{k}={x:.2f}" for k, x in m.items()))
        report[name] = rep
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
