"""Object-box extraction for TAO-EC.

Ports TAO/pre_processing/bboxes.py (itself from HF2VAD) with ONE substitution:
Detectron2 Mask R-CNN R50-FPN (COCO)  ->  torchvision maskrcnn_resnet50_fpn (COCO, same architecture family).
The post-processing (min area, overlap removal, temporal-gradient foreground boxes) is copied verbatim so
the box statistics stay as close as possible to the original pipeline.
"""
import cv2
import numpy as np
import torch
from tao_ec.device import DEVICE
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn

DATASET_CFGS = {
    "ped2": {"confidence_threshold": 0.5, "min_area": 10 * 10, "cover_threshold": 0.6, "binary_threshold": 18,
             "gauss_mask_size": 3, "contour_min_area": 10 * 10},
    "avenue": {"confidence_threshold": 0.8, "min_area": 20 * 20, "cover_threshold": 0.6, "binary_threshold": 18,
               "gauss_mask_size": 5, "contour_min_area": 40 * 40},
    "shanghaitech": {"confidence_threshold": 0.8, "min_area": 8 * 8, "cover_threshold": 0.65, "binary_threshold": 15,
                     "gauss_mask_size": 5, "contour_min_area": 40 * 40},
    # generic CCTV footage for the demo: person-sized objects, moderate confidence
    "generic": {"confidence_threshold": 0.5, "min_area": 12 * 12, "cover_threshold": 0.6, "binary_threshold": 18,
                "gauss_mask_size": 5, "contour_min_area": 30 * 30},
}


class TorchvisionPredictor:
    """Drop-in replacement for TAO's Detectron2 `Predictor`: returns (boxes[N,4] xyxy, classes[N]).
    Classes are converted to Detectron2's contiguous COCO ids (0 = person) so downstream code is unchanged."""

    def __init__(self, confidence_threshold=0.5, device=DEVICE):
        self.device = torch.device(device)
        self.model = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.COCO_V1,
                                           box_score_thresh=confidence_threshold).eval().to(self.device)

    @torch.no_grad()
    def __call__(self, img_bgr):
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255).to(self.device)
        out = self.model([t])[0]
        boxes = out["boxes"].cpu().numpy()
        classes = (out["labels"].cpu().numpy() - 1).astype(np.int64)  # torchvision 1 = person -> 0
        return boxes, classes


def get_objects_bboxes(img, predictor, min_area, dataset_name):
    bboxes, classes = predictor(img)
    if dataset_name == "avenue":
        bboxes, classes = bboxes[classes == 0], classes[classes == 0]
    if len(bboxes) == 0:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)
    x1, y1, x2, y2 = bboxes[:, 0], bboxes[:, 1], bboxes[:, 2], bboxes[:, 3]
    bbox_areas = (y2 - y1 + 1) * (x2 - x1 + 1)
    keep = bbox_areas >= min_area
    return bboxes[keep], bbox_areas[keep], classes[keep]


def delete_overlapped_bboxes(bboxes, bbox_areas, cover_threshold, classes):
    if len(bboxes) == 0:
        return bboxes, classes
    x1, y1, x2, y2 = bboxes[:, 0], bboxes[:, 1], bboxes[:, 2], bboxes[:, 3]
    sort_idx = bbox_areas.argsort()
    keep_idx = []
    for i in range(sort_idx.size):
        x11 = np.maximum(x1[sort_idx[i]], x1[sort_idx[i + 1:]])
        y11 = np.maximum(y1[sort_idx[i]], y1[sort_idx[i + 1:]])
        x22 = np.minimum(x2[sort_idx[i]], x2[sort_idx[i + 1:]])
        y22 = np.minimum(y2[sort_idx[i]], y2[sort_idx[i + 1:]])
        w = np.maximum(0, x22 - x11 + 1)
        h = np.maximum(0, y22 - y11 + 1)
        overlaps = w * h
        ratios = overlaps / bbox_areas[sort_idx[i]]
        if ratios[ratios > cover_threshold].size == 0:
            keep_idx.append(sort_idx[i])
    return bboxes[keep_idx], classes[keep_idx]


def get_foreground_bboxes(prev_img, cur_img, bboxes, area_threshold, binary_threshold, gauss_mask_size):
    """Temporal-gradient boxes for moving things the detector missed (verbatim logic from bboxes.py)."""
    extend = 2
    img1 = cv2.GaussianBlur(prev_img, (gauss_mask_size, gauss_mask_size), 0)
    img2 = cv2.GaussianBlur(cur_img, (gauss_mask_size, gauss_mask_size), 0)
    grad = cv2.absdiff(img1, img2)
    sum_grad = cv2.threshold(grad, binary_threshold, 255, cv2.THRESH_BINARY)[1]
    for bbox in bboxes:
        b = bbox.astype(np.int32)
        ey1, ey2 = np.maximum(0, b[1] - extend), np.minimum(b[3] + extend, sum_grad.shape[0])
        ex1, ex2 = np.maximum(0, b[0] - extend), np.minimum(b[2] + extend, sum_grad.shape[1])
        sum_grad[ey1:ey2 + 1, ex1:ex2 + 1] = 0
    sum_grad = cv2.cvtColor(sum_grad, cv2.COLOR_BGR2GRAY)
    contours, _ = cv2.findContours(sum_grad, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = (w + 1) * (h + 1)
        if area > area_threshold and w / h < 10 and h / w < 10:
            final.append([max(0, x - extend), max(0, y - extend),
                          min(x + w + extend, sum_grad.shape[1]), min(y + h + extend, sum_grad.shape[0])])
    return np.array(final, dtype=np.float32).reshape(-1, 4)


def boxes_for_frame(prev_img, cur_img, predictor, dataset_name):
    """Full per-frame box pipeline. Returns (boxes[N,4] float32, classes[N] int)."""
    cfg = DATASET_CFGS[dataset_name]
    obj_boxes, areas, classes = get_objects_bboxes(cur_img, predictor, cfg["min_area"], dataset_name)
    obj_boxes, classes = delete_overlapped_bboxes(obj_boxes, areas, cfg["cover_threshold"], classes)
    fg = get_foreground_bboxes(prev_img, cur_img, obj_boxes, cfg["contour_min_area"],
                               cfg["binary_threshold"], cfg["gauss_mask_size"])
    if fg.shape[0] > 0:
        obj_boxes = np.concatenate((obj_boxes.astype(np.float32), fg), axis=0)
        classes = np.concatenate((classes, np.zeros(len(fg), dtype=np.int64)), axis=0)
    return obj_boxes.astype(np.float32), classes
