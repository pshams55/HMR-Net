import contextlib
import io

import numpy as np
import torch

# Size ranges used in the paper: S < 32x32, 32x32 <= M < 64x64, L >= 64x64 (after resizing).
AREA_RANGES = [[0, 1e10], [0, 32 ** 2], [32 ** 2, 64 ** 2], [64 ** 2, 1e10]]
AREA_LABELS = ["all", "small", "medium", "large"]


def _coco_gt(dataset):
    images, annotations, cats = [], [], set()
    ann_id = 1
    for info in dataset.images:
        images.append({"id": info["id"], "width": info["width"], "height": info["height"]})
        for a in dataset.anns[info["id"]]:
            x, y, w, h = a["bbox"]
            if w <= 1 or h <= 1:
                continue
            label = dataset.label_map[a["category_id"]]
            cats.add(label)
            annotations.append({"id": ann_id, "image_id": info["id"], "bbox": [x, y, w, h],
                                "area": w * h, "category_id": label, "iscrowd": 0})
            ann_id += 1
    return {"images": images, "annotations": annotations,
            "categories": [{"id": c} for c in sorted(cats)]}


def _crop_origins(size, crop, stride):
    o = list(range(0, max(size - crop, 0) + 1, stride))
    if o[-1] != max(size - crop, 0):
        o.append(size - crop)
    return o


@torch.no_grad()
def tta_detect(model, images, ds_ids, modes, nms_thresh=0.5, keep=100, zoom_crop=400, zoom_stride=200,
               edge=3.0, chunk=6):
    """Test-time augmentation for one batch; returns one {boxes, scores, labels} dict per image.

    modes: subset of {"flip", "zoom"}. The plain image is always included.
      flip - horizontally flipped image.
      zoom - overlapping zoom_crop x zoom_crop sub-crops (stride zoom_stride); the detector resizes each
             to its input size (800), i.e. small objects are seen enlarged. Boxes cut by an inner crop
             border are dropped (an overlapping crop or the plain pass contains the whole object).
    All passes are merged with class-wise NMS (nms_thresh) and the top ``keep`` are kept.
    """
    from torchvision.ops import batched_nms

    outs = []
    for img, d in zip(images, ds_ids.tolist()):
        H, W = img.shape[-2:]
        ims, meta = [img], [(0, 0, False, None)]
        if "flip" in modes:
            ims.append(img.flip(-1))
            meta.append((0, 0, True, None))
        if "zoom" in modes and min(H, W) > zoom_crop:
            for y0 in _crop_origins(H, zoom_crop, zoom_stride):
                for x0 in _crop_origins(W, zoom_crop, zoom_stride):
                    ims.append(img[:, y0:y0 + zoom_crop, x0:x0 + zoom_crop])
                    meta.append((x0, y0, False, zoom_crop))
        B, S, L = [], [], []
        for i in range(0, len(ims), chunk):
            part = ims[i:i + chunk]
            dets = model(part, dataset_ids=torch.full((len(part),), d, dtype=torch.long, device=img.device))
            for o, (x0, y0, flipped, c) in zip(dets, meta[i:i + chunk]):
                b, s, l = o["boxes"].float(), o["scores"].float(), o["labels"]
                if flipped:
                    b = torch.stack([W - b[:, 2], b[:, 1], W - b[:, 0], b[:, 3]], -1)
                if c is not None:
                    cut = ((b[:, 0] < edge) & (x0 > 0)) | ((b[:, 1] < edge) & (y0 > 0)) | \
                          ((b[:, 2] > c - edge) & (x0 + c < W)) | ((b[:, 3] > c - edge) & (y0 + c < H))
                    b, s, l = b[~cut], s[~cut], l[~cut]
                    b = b + torch.tensor([x0, y0, x0, y0], device=b.device, dtype=b.dtype)
                B.append(b)
                S.append(s)
                L.append(l)
        b, s, l = torch.cat(B), torch.cat(S), torch.cat(L)
        k = batched_nms(b, s, l, nms_thresh)[:keep]
        outs.append({"boxes": b[k], "scores": s[k], "labels": l[k]})
    return outs


@torch.no_grad()
def predict(model, loader, device, head=None, valid_labels=None, keep_top=None, tta=None):
    """Runs the model and returns COCO-style results with unified label ids.

    keep_top: after dropping labels outside ``valid_labels`` keep at most this many detections per
    image (highest scores). Used together with a larger detector top-k so that detections of classes
    the test set does not have do not take slots away from valid ones.
    tta: None or dict of tta_detect keyword arguments (``modes`` required).
    """
    model.eval()
    results = []
    for images, targets, ds_ids in loader:
        images = [img.to(device) for img in images]
        if tta:
            outputs = tta_detect(model, images, ds_ids, **tta)
        else:
            outputs = model(images, dataset_ids=ds_ids.to(device))
        for t, o in zip(targets, outputs):
            boxes = o["boxes"].cpu()
            scores = o["scores"].cpu()
            labels = o["labels"].cpu()
            if head is not None:
                labels = head.decode(labels)
            dets = [(b, s, l) for b, s, l in zip(boxes.tolist(), scores.tolist(), labels.tolist())
                    if valid_labels is None or l in valid_labels]
            if keep_top is not None:
                dets = sorted(dets, key=lambda d: -d[1])[:keep_top]
            for b, s, l in dets:
                results.append({"image_id": int(t["image_id"]), "category_id": int(l),
                                "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]], "score": float(s)})
    return results


def _cocoeval(gt_dict, results, iou_thrs=None, max_dets=(1, 10, 100)):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = gt_dict
        gt.createIndex()
        dt = gt.loadRes(results) if results else COCO()
        ev = COCOeval(gt, dt, "bbox")
        ev.params.areaRng = AREA_RANGES
        ev.params.areaRngLbl = AREA_LABELS
        ev.params.maxDets = list(max_dets)
        if iou_thrs is not None:
            ev.params.iouThrs = np.array(iou_thrs)
        ev.evaluate()
        ev.accumulate()
    return ev


def _mean_valid(x):
    x = x[x > -1]
    return float(x.mean()) * 100 if x.size else 0.0


def detection_metrics(dataset, results, max_dets=100):
    """AP, AP50, AP75, APS, APM, APL and their average (as reported in Tables I-VIII).
    max_dets: detections per image counted by COCOeval (COCO default 100)."""
    if not results:
        return {k: 0.0 for k in ["AP", "AP50", "AP75", "APS", "APM", "APL", "Avg"]}
    ev = _cocoeval(_coco_gt(dataset), results, max_dets=(1, 10, max_dets))
    p = ev.eval["precision"]                                      # [T, R, K, A, M]
    m = len(ev.params.maxDets) - 1
    out = {
        "AP": _mean_valid(p[:, :, :, 0, m]),
        "AP50": _mean_valid(p[0, :, :, 0, m]),
        "AP75": _mean_valid(p[5, :, :, 0, m]),
        "APS": _mean_valid(p[:, :, :, 1, m]),
        "APM": _mean_valid(p[:, :, :, 2, m]),
        "APL": _mean_valid(p[:, :, :, 3, m]),
    }
    out["Avg"] = float(np.mean(list(out.values())))
    return out


def zsd_metrics(dataset, results):
    """Recall@100 at IoU 0.4/0.5/0.6 and mAP at IoU 0.5 on unseen-only test images."""
    if not results:
        return {"RE@100_0.4": 0.0, "RE@100_0.5": 0.0, "RE@100_0.6": 0.0, "mAP": 0.0}
    gt = _coco_gt(dataset)
    ev = _cocoeval(gt, results, iou_thrs=[0.4, 0.5, 0.6], max_dets=(100,))
    r = ev.eval["recall"]                                         # [T, K, A, M]
    p = ev.eval["precision"]                                      # [T, R, K, A, M]
    return {
        "RE@100_0.4": _mean_valid(r[0, :, 0, 0]),
        "RE@100_0.5": _mean_valid(r[1, :, 0, 0]),
        "RE@100_0.6": _mean_valid(r[2, :, 0, 0]),
        "mAP": _mean_valid(p[1, :, :, 0, 0]),
    }


@torch.no_grad()
def expert_usage(model, loader, device, num_datasets):
    """Counts of domain-expert assignments per dataset (cf. Figs. 13-14)."""
    model.eval()
    E = model.domain.num_experts
    counts = torch.zeros(num_datasets, E, dtype=torch.long)
    for images, _, ds_ids in loader:
        images = [img.to(device) for img in images]
        _, routing = model(images, dataset_ids=ds_ids.to(device), return_routing=True)
        if "domain_expert" not in routing:
            break
        for d, e in zip(ds_ids.tolist(), routing["domain_expert"].cpu().tolist()):
            counts[d, e] += 1
    return counts
