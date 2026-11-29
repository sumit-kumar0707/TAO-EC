"""Zero-shot event classification of tracked anomalous objects (the TAO-EC extension). Inference only.

Primary : X-CLIP (microsoft/xclip-base-patch32, Kinetics-400, 8 frames) - a temporal video-text model.
Baseline: CLIP ViT-B/16 image-text similarity averaged over the same frames (no temporal modelling).
Neither model is trained or fine-tuned here; the class vocabulary is just a list of text prompts.
"""
import numpy as np
import torch
from tao_ec.device import DEVICE


def sample_indices(n, k):
    """k evenly spaced indices in [0, n). Repeats frames if n < k (short tracks)."""
    if n <= 0:
        return []
    return np.linspace(0, n - 1, num=k).round().astype(int).tolist()


def crop_with_context(frame_bgr, box, context=1.0, min_side=96, out=224):
    """Square crop around `box` enlarged by `context` x its larger side (tiny Ped2 objects need surroundings),
    letterboxed to out x out. Returns RGB uint8."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * (1 + context)
    side = max(side, min_side)
    sx1, sy1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    sx2, sy2 = int(min(w, cx + side / 2)), int(min(h, cy + side / 2))
    crop = frame_bgr[sy1:sy2, sx1:sx2]
    import cv2
    ch, cw = crop.shape[:2]
    scale = out / max(ch, cw)
    crop = cv2.resize(crop, (max(1, int(cw * scale)), max(1, int(ch * scale))))
    canvas = np.zeros((out, out, 3), np.uint8)
    oy, ox = (out - crop.shape[0]) // 2, (out - crop.shape[1]) // 2
    canvas[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    return canvas[..., ::-1].copy()


class XClipZeroShot:
    def __init__(self, name="microsoft/xclip-base-patch32", device=DEVICE):
        from transformers import AutoProcessor, XCLIPModel
        self.device = torch.device(device)
        self.processor = AutoProcessor.from_pretrained(name)
        self.model = XCLIPModel.from_pretrained(name).eval().to(self.device)
        self.num_frames = int(self.model.config.vision_config.num_frames)
        self.name = name

    @torch.no_grad()
    def __call__(self, frames_rgb, prompts):
        """frames_rgb: list of (H,W,3) uint8 RGB in temporal order. Returns probs (len(prompts),)."""
        idx = sample_indices(len(frames_rgb), self.num_frames)
        video = [frames_rgb[i] for i in idx]
        try:
            inputs = self.processor(text=prompts, videos=[video], return_tensors="pt", padding=True)
        except Exception:  # processor API differences between transformers versions
            inputs = self.processor(text=prompts, videos=[np.stack(video)], return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        out = self.model(**inputs)
        return out.logits_per_video.softmax(dim=1)[0].cpu().numpy()


class ClipFrameAverage:
    """Non-temporal baseline: mean of per-frame CLIP image embeddings vs. prompt embeddings."""

    def __init__(self, name="openai/clip-vit-base-patch16", device=DEVICE, num_frames=8):
        from transformers import CLIPModel, CLIPProcessor
        self.device = torch.device(device)
        self.processor = CLIPProcessor.from_pretrained(name)
        self.model = CLIPModel.from_pretrained(name).eval().to(self.device)
        self.num_frames = num_frames

    @torch.no_grad()
    def __call__(self, frames_rgb, prompts):
        idx = sample_indices(len(frames_rgb), self.num_frames)
        images = [frames_rgb[i] for i in idx]
        inputs = self.processor(text=prompts, images=images, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        from tao_ec.features import as_tensor
        img = as_tensor(self.model.get_image_features(pixel_values=inputs["pixel_values"]))
        txt = as_tensor(self.model.get_text_features(input_ids=inputs["input_ids"],
                                                     attention_mask=inputs["attention_mask"]))
        img = img / img.norm(dim=-1, keepdim=True)
        txt = txt / txt.norm(dim=-1, keepdim=True)
        sim = (img.mean(0, keepdim=True) @ txt.T) * self.model.logit_scale.exp()
        return sim.softmax(dim=1)[0].cpu().numpy()


PROMPTS_PED2 = {
    "walking": ["a person walking on a footpath", "pedestrians walking"],
    "bicycle": ["a person riding a bicycle", "a cyclist riding through a crowd of pedestrians"],
    "skateboard": ["a person riding a skateboard", "a skateboarder on a footpath"],
    "vehicle": ["a small vehicle or cart driving on a footpath", "a car driving among pedestrians"],
}

PROMPTS_EVENTS = {
    "normal": ["people walking normally", "a person doing everyday activities at home",
               "a quiet street with normal traffic", "people standing and talking calmly"],
    "fall": ["a person falling down to the ground", "a person collapsing and lying on the floor"],
    "fight": ["two people fighting and hitting each other", "a violent brawl between people",
              "people punching and kicking each other"],
    "accident": ["a road accident with a vehicle crashing", "a car crash on the road",
                 "a vehicle hitting a person or another vehicle"],
}


def prompt_lists(prompt_dict):
    """Flatten {class: [prompts]} -> (labels, prompts, owner) where owner[i] is the class index of prompts[i].
    Several prompts per class = prompt ensembling (standard zero-shot practice, no training)."""
    labels, prompts, owner = list(prompt_dict.keys()), [], []
    for ci, v in enumerate(prompt_dict.values()):
        v = [v] if isinstance(v, str) else list(v)
        prompts += v
        owner += [ci] * len(v)
    return labels, prompts, owner


def class_probs(prompt_probs, owner, n_classes):
    """Sum the softmax probability mass of all prompts belonging to each class."""
    out = np.zeros(n_classes, dtype=np.float32)
    for pr, o in zip(prompt_probs, owner):
        out[o] += pr
    return out
