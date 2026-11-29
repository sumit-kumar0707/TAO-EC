"""Robust filtering (TAO Algorithm 1) + SAM2 video prompting/propagation, ported from TAO/robust_filtering.py.

Differences from the original file: no hard-coded paths or GPU ids, SAM2.1 checkpoints auto-downloaded, device
auto-selected, parameters exposed, per-clip results returned. The association logic (inherit from the previous k
frames, confirm new targets with the next k frames, re-prompt every `frame_interval` frames) is kept.
TAO-EC additions (both optional, on by default, documented as deviations):
  * `reuse_ids`: before creating a new object id, match the candidate box against the LAST KNOWN box of every existing
    object (not only boxes from the previous k frames); a match re-uses that id. Prevents one physical object getting
    several ids when anomalous prompts are sparse (gap > k frames).
  * `bidirectional`: after forward propagation, propagate backwards from the first prompted frame so frames before the
    first confident prompt also receive masks.
"""
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import euclidean
from tao_ec.device import DEVICE

SAM2_MODELS = {
    "tiny": ("configs/sam2.1/sam2.1_hiera_t.yaml", "sam2.1_hiera_tiny.pt"),
    "small": ("configs/sam2.1/sam2.1_hiera_s.yaml", "sam2.1_hiera_small.pt"),
    "base_plus": ("configs/sam2.1/sam2.1_hiera_b+.yaml", "sam2.1_hiera_base_plus.pt"),
    "large": ("configs/sam2.1/sam2.1_hiera_l.yaml", "sam2.1_hiera_large.pt"),
}
SAM2_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"


def ensure_checkpoint(model, ckpt_dir):
    cfg, fname = SAM2_MODELS[model]
    path = Path(ckpt_dir) / fname
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {fname} ...")
        urllib.request.urlretrieve(SAM2_URL + fname, path)
    return cfg, path


def load_predictor(model="tiny", ckpt_dir="checkpoints", device=DEVICE, image_size=1024):
    """image_size: SAM2 resizes every frame to image_size x image_size (official 1024). For 240x360 CCTV frames on
    a CPU, 512 cuts the image-encoder cost ~4x; the Hiera position embeddings are interpolated by SAM2 itself."""
    from sam2.build_sam import build_sam2_video_predictor
    cfg, ckpt = ensure_checkpoint(model, ckpt_dir)
    overrides = [f"++model.image_size={int(image_size)}"] if int(image_size) != 1024 else []
    predictor = build_sam2_video_predictor(cfg, str(ckpt), device=torch.device(device),
                                           hydra_overrides_extra=overrides)
    if True:  # SAM2 stores memory-bank features as bfloat16 (it expects an autocast context); without autocast the
        # memory attention runs in float32, so cast the memory tensors back before they reach the attention layers.
        ma = predictor.memory_attention
        orig_forward = ma.forward

        def forward_fp32(curr, memory, curr_pos=None, memory_pos=None, num_obj_ptr_tokens=0):
            memory = memory.float()
            if torch.is_tensor(memory_pos):
                memory_pos = memory_pos.float()
            if torch.is_tensor(curr):
                curr = curr.float()
            return orig_forward(curr, memory, curr_pos=curr_pos, memory_pos=memory_pos,
                                num_obj_ptr_tokens=num_obj_ptr_tokens)

        ma.forward = forward_fp32
    return predictor


def calculate_iou(a, b):
    xA, yA, xB, yB = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = (a[2] - a[0]) * (a[3] - a[1])
    areaB = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(areaA + areaB - inter + 1e-9)


def check_proximity(a, b, distance_threshold, iou_threshold=None):
    a = [int(c) for c in a]
    b = [int(c) for c in b]
    ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
    cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    d = euclidean(ca, cb)
    if iou_threshold is None:
        return d <= distance_threshold
    return d <= distance_threshold or calculate_iou(a, b) >= iou_threshold


def plan_prompts(box_data, k=5, m=3, iou_threshold=0.3, distance_threshold=20, frame_interval=5, reuse_ids=True,
                 max_reuse_distance=80):
    """Algorithm 1 without SAM2: decides object ids and which (frame, id, box) prompts to send.
    box_data: {frame_idx: [((x1,y1,x2,y2), score), ...]}  ->  (prompts list, n_objects)."""
    frames_with_boxes = sorted(f for f, b in box_data.items() if b)
    prompts, box_id, last_box, global_id = [], {}, {}, 0
    if not frames_with_boxes:
        return prompts, 0
    last_frame = frames_with_boxes[-1]

    def assign(frame_idx, box, oid, prompt):
        box_id[(frame_idx, tuple(box))] = oid
        last_box[oid] = (frame_idx, tuple(box))
        if prompt:
            prompts.append((frame_idx, oid, tuple(float(v) for v in box)))

    first = frames_with_boxes[0]
    for box, _ in box_data[first]:
        confirmed = any(check_proximity(box, nb, distance_threshold, iou_threshold)
                        for nf in range(first + 1, first + k + 1) for nb, _ in box_data.get(nf, []))
        if confirmed:
            assign(first, box, global_id, True)
            global_id += 1

    for frame_idx in frames_with_boxes[1:]:
        box_list = box_data[frame_idx]
        used = set()
        # Step 1 (original): inherit an id from a nearby box in the previous k frames
        for box, _ in box_list:
            inherited = None
            for pf in range(max(0, frame_idx - k), frame_idx):
                for pb, _ in box_data.get(pf, []):
                    pid = box_id.get((pf, tuple(pb)))
                    if pid is not None and pid not in used and check_proximity(box, pb, distance_threshold,
                                                                              iou_threshold):
                        inherited = pid
                        break
                if inherited is not None:
                    break
            if inherited is not None:
                assign(frame_idx, box, inherited, False)
                used.add(inherited)
        # Step 2: unassigned boxes -> reuse an existing object (TAO-EC) or confirm a new one (original)
        for box, _ in box_list:
            if box_id.get((frame_idx, tuple(box))) is not None:
                continue
            if reuse_ids:
                # gap-scaled association: an object may move ~distance_threshold px per frame between sparse prompts
                cands = [(lf, oid) for oid, (lf, lb) in last_box.items()
                         if oid not in used and lf < frame_idx
                         and check_proximity(box, lb, min(distance_threshold * (frame_idx - lf), max_reuse_distance),
                                             iou_threshold)]
                if cands:
                    oid = max(cands)[1]                   # most recently seen matching object
                    assign(frame_idx, box, oid, True)      # re-prompt it so SAM2 re-anchors the mask
                    used.add(oid)
                    continue
            hits = 0
            for nf in range(frame_idx + 1, min(frame_idx + k + 1, last_frame + 1)):
                if any(check_proximity(box, nb, distance_threshold, iou_threshold) for nb, _ in box_data.get(nf, [])):
                    hits += 1
            if hits >= m:
                assign(frame_idx, box, global_id, True)
                used.add(global_id)
                global_id += 1
        # Step 3 (original): re-prompt every `frame_interval` frames
        if frame_idx % frame_interval == 0:
            for box, _ in box_list:
                oid = box_id.get((frame_idx, tuple(box)))
                if oid is not None and (frame_idx, oid, tuple(float(v) for v in box)) not in prompts:
                    prompts.append((frame_idx, oid, tuple(float(v) for v in box)))
    return prompts, global_id


def _prompt(predictor, state, frame_idx, obj_id, box):
    cx, cy = int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2)
    predictor.add_new_points_or_box(inference_state=state, frame_idx=frame_idx, obj_id=obj_id,
                                    points=np.array([(cx, cy)], dtype=np.float32),
                                    labels=np.ones(1, dtype=np.int32), box=np.array(box, dtype=np.float32))


def track_clip(predictor, *args, **kwargs):
    """box_data: {frame_idx: [((x1,y1,x2,y2), score), ...]} from Stage 5.
    Returns (segments {frame_idx: {obj_id: logits (H,W) float16}}, info dict).
    On CUDA the official bfloat16 autocast context is used (as in the SAM2 notebooks); on CPU plain float32."""
    dev = torch.device(getattr(predictor, "device", "cpu"))
    if dev.type == "cuda":
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return _track_clip(predictor, *args, **kwargs)
    return _track_clip(predictor, *args, **kwargs)


@torch.inference_mode()
def _track_clip(predictor, frames_dir, box_data, k=5, m=3, iou_threshold=0.3, distance_threshold=20,
                frame_interval=5, reuse_ids=True, bidirectional=True, entry_margin=4, log=print):
    t0 = time.time()
    on_cpu = torch.device(getattr(predictor, "device", "cpu")).type == "cpu"
    state = predictor.init_state(video_path=str(frames_dir), offload_video_to_cpu=on_cpu, offload_state_to_cpu=on_cpu)
    predictor.reset_state(state)
    prompts, n_objects = plan_prompts(box_data, k, m, iou_threshold, distance_threshold, frame_interval, reuse_ids)
    info = {"n_prompts": len(prompts), "n_objects": n_objects, "n_frames": state["num_frames"]}
    segments = {}
    if n_objects > 0:
        for frame_idx, oid, box in sorted(prompts):
            _prompt(predictor, state, frame_idx, oid, box)
        for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(state):
            segments[out_frame_idx] = {int(o): out_mask_logits[i][0].cpu().numpy().astype(np.float16)
                                       for i, o in enumerate(out_obj_ids)}
        first_prompt = min(f for f, _, _ in prompts)
        if bidirectional and first_prompt > 0:
            for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(
                    state, start_frame_idx=first_prompt, reverse=True):
                if out_frame_idx not in segments:
                    segments[out_frame_idx] = {int(o): out_mask_logits[i][0].cpu().numpy().astype(np.float16)
                                               for i, o in enumerate(out_obj_ids)}
        if entry_margin >= 0 and segments:
            # objects first prompted at the frame border are entering the scene: they cannot exist before that frame
            H, W = next(iter(next(iter(segments.values())).values())).shape
            first = {}
            for f, oid, box in sorted(prompts):
                first.setdefault(oid, (f, box))
            entering = {oid for oid, (f, (x1, y1, x2, y2)) in first.items()
                        if x1 <= entry_margin or y1 <= entry_margin or x2 >= W - 1 - entry_margin
                        or y2 >= H - 1 - entry_margin}
            for fi in list(segments):
                for oid in list(segments[fi]):
                    if oid in entering and fi < first[oid][0]:
                        del segments[fi][oid]
            info["entering_objects"] = sorted(entering)
    info["seconds"] = time.time() - t0
    log(f"  objects {n_objects}, prompts {len(prompts)}, frames {info['n_frames']}, {info['seconds']:.0f}s")
    return segments, info
