"""Optical flow, per-box velocity histograms and CLIP deep features (CPU).

Substitutions vs. TAO/extract_anomalous_boxes/feature_extraction.py:
  * FlowNet2 (CUDA-only)  -> torchvision RAFT-small on CPU at native resolution (or OpenCV DIS, --flow dis)
  * OpenAI `clip` package -> transformers CLIPModel 'openai/clip-vit-base-patch16' (same weights, same 512-d
    projected image embedding that clip.encode_image returns)
The velocity histogram (`extract_velocity`) and the crop/resize/normalise logic are copied from the original.
"""
import cv2
import numpy as np
import torch
from scipy.ndimage import uniform_filter
from tao_ec.device import DEVICE

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
PATCH = 224


# ----------------------------------------------------------------------------- optical flow
class RaftFlow:
    def __init__(self, device=DEVICE):
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
        self.device = torch.device(device)
        self.model = raft_small(weights=Raft_Small_Weights.DEFAULT).eval().to(self.device)
        self.transforms = Raft_Small_Weights.DEFAULT.transforms()

    @torch.no_grad()
    def __call__(self, prev_bgr, cur_bgr):
        """Returns flow (H, W, 2) float32 from prev -> cur, like the original (im1 = previous, im2 = current)."""
        h, w = cur_bgr.shape[:2]
        H, W = (h + 7) // 8 * 8, (w + 7) // 8 * 8
        a = cv2.resize(cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2RGB), (W, H))
        b = cv2.resize(cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2RGB), (W, H))
        ta = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0)
        tb = torch.from_numpy(b).permute(2, 0, 1).unsqueeze(0)
        ta, tb = self.transforms(ta, tb)
        flow = self.model(ta.to(self.device), tb.to(self.device))[-1][0].cpu().numpy().transpose(1, 2, 0)
        if (H, W) != (h, w):
            flow = cv2.resize(flow, (w, h))
            flow[..., 0] *= w / W
            flow[..., 1] *= h / H
        return flow.astype(np.float32)


class DisFlow:
    """Fast CPU fallback (OpenCV DIS, preset MEDIUM)."""

    def __init__(self):
        self.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def __call__(self, prev_bgr, cur_bgr):
        g1 = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY)
        return self.dis.calc(g1, g2, None).astype(np.float32)


def make_flow(kind="raft"):
    return RaftFlow() if kind == "raft" else DisFlow()


# ----------------------------------------------------------------------------- velocity (verbatim)
def extract_velocity(flow, magnitude, orientation, orientations=8, motion_threshold=0.0):
    orientation = orientation * (180 / np.pi)
    cy, cx = flow.shape[:2]
    orientation_histogram = np.zeros(orientations)
    subsample = np.index_exp[cy // 2:cy:cy, cx // 2:cx:cx]
    for i in range(orientations):
        temp_ori = np.where(orientation < 360 / orientations * (i + 1), orientation, -1)
        temp_ori = np.where(orientation >= 360 / orientations * i, temp_ori, -1)
        cond2 = (temp_ori > -1) * (magnitude >= motion_threshold)
        temp_mag = np.where(cond2, magnitude, 0)
        temp_filt = uniform_filter(temp_mag, size=(cy, cx))
        orientation_histogram[i] = float(np.asarray(temp_filt[subsample]).reshape(-1)[0])  # numpy>=2.3 safe
    return orientation_histogram


def crop_resize(img_hwc, box, size=PATCH):
    """get_foreground() from video_dataset.py: ceil the coords, crop, resize to size x size (aspect ignored)."""
    x1, x2 = int(np.ceil(box[0])), int(np.ceil(box[2]))
    y1, y2 = int(np.ceil(box[1])), int(np.ceil(box[3]))
    h, w = img_hwc.shape[:2]
    x1, y1 = max(0, min(x1, w - 1)), max(0, min(y1, h - 1))
    x2, y2 = max(x1 + 1, min(x2, w)), max(y1 + 1, min(y2, h))
    return cv2.resize(img_hwc[y1:y2, x1:x2], (size, size))


def velocity_features(flow_hw2, boxes, bins=1):
    """One velocity histogram per box (or one for the whole frame when there are no boxes)."""
    crops = [crop_resize(flow_hw2, b) for b in boxes] if len(boxes) else [cv2.resize(flow_hw2, (PATCH, PATCH))]
    feats = []
    for fl in crops:
        _, ang = cv2.cartToPolar(fl[..., 0], fl[..., 1])
        mag = np.sqrt(fl[..., 0] ** 2) + np.sqrt(fl[..., 1] ** 2)    # L1 magnitude as in the original
        feats.append(extract_velocity(fl, mag, ang, orientations=bins)[None])
    return np.concatenate(feats, 0).astype(np.float32)


# ----------------------------------------------------------------------------- CLIP deep features
def as_tensor(out):
    """transformers < 5 returns the projected embedding tensor; >= 5 wraps it as BaseModelOutputWithPooling."""
    return out if torch.is_tensor(out) else out.pooler_output


class ClipEncoder:
    def __init__(self, device=DEVICE, name="openai/clip-vit-base-patch16"):
        from transformers import CLIPModel
        self.device = torch.device(device)
        self.model = CLIPModel.from_pretrained(name).eval().to(self.device)

    @torch.no_grad()
    def __call__(self, crops_bgr_224):
        """crops: list of (224,224,3) BGR uint8 -> (N,512) float32 projected image embeddings."""
        arr = np.stack([c[..., ::-1] for c in crops_bgr_224]).astype(np.float32) / 255.0   # BGR->RGB
        arr = (arr - CLIP_MEAN) / CLIP_STD
        t = torch.from_numpy(arr).permute(0, 3, 1, 2).to(self.device)
        feats = []
        for i in range(0, len(t), 64):
            feats.append(as_tensor(self.model.get_image_features(pixel_values=t[i:i + 64])).cpu().numpy())
        return np.concatenate(feats, 0).astype(np.float32)


def deep_features(encoder, img_bgr, boxes):
    crops = [crop_resize(img_bgr, b) for b in boxes] if len(boxes) else [cv2.resize(img_bgr, (PATCH, PATCH))]
    return encoder(crops)
