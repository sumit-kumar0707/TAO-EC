"""Export helpers for the web dashboard: per-frame overlay geometry (boxes + mask polygons) and browser-playable
H.264 videos. Pure post-processing of the pipeline outputs; nothing here touches detection, scoring or tracking."""
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np


def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def mask_polygons(mask, epsilon=0.6, min_points=3):
    """Binary mask -> list of flat polygons [x0, y0, x1, y1, ...] (external contours, slightly simplified)."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if len(c) < min_points or cv2.contourArea(c) < 4:
            continue
        c = cv2.approxPolyDP(c, epsilon, True)
        if len(c) >= min_points:
            polys.append([int(v) for v in c.reshape(-1)])
    return polys


def write_overlays(segments, events, out_path, fps, size, min_pixels=20):
    """segments: {frame_idx: {obj_id: logits (H, W)}} from track_clip; events: {obj_id: {...}} from the classifier.
    Writes {fps, size, frames: {frame_idx: [{id, box, area, polys}]}} so the browser can draw real masks/boxes."""
    frames = {}
    for fi in sorted(segments):
        items = []
        for oid, logits in segments[fi].items():
            m = np.asarray(logits) > 0
            if m.sum() < min_pixels:
                continue
            ys, xs = np.where(m)
            items.append({"id": int(oid), "box": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                          "area": int(m.sum()), "polys": mask_polygons(m)})
        if items:
            frames[str(fi)] = items
    data = {"fps": float(fps), "size": [int(size[0]), int(size[1])], "frames": frames,
            "objects": {str(k): v for k, v in events.items()}}
    Path(out_path).write_text(json.dumps(data, separators=(",", ":")))
    return data


def write_h264_from_frames(frames_dir, fps, out_path, pattern="%d.jpg"):
    """Encode the extracted JPEG frames into an H.264 mp4 that every browser can play."""
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-framerate", f"{fps:.4f}", "-i",
           str(Path(frames_dir) / pattern), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
           "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-movflags", "+faststart", str(out_path)]
    subprocess.run(cmd, check=True)
    return out_path


def transcode_h264(src, dst):
    """Re-encode an OpenCV mp4v file into H.264 (same frames, same fps)."""
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-crf", "20", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-movflags", "+faststart", str(dst)]
    subprocess.run(cmd, check=True)
    return dst
