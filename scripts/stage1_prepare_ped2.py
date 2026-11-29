"""Stage 1: unpack UCSD Ped2 and convert it to the folder layout used by TAO / AI-VAD.

Produces
  data/ped2/training/frames/<vid>/<i>.jpg      16 clips, 0-based frame names
  data/ped2/testing/frames/<vid>/<i>.jpg       12 clips
  data/ped2/testing/gt_masks/<vid>/<i>.png     pixel-level GT (0/255) for every test frame
  data/ped2/train_clip_lengths.npy, test_clip_lengths.npy   cumulative frame counts (count_frames.py format)
  data/ped2/test_frame_gt.npy                  per-frame 0/1 labels, concatenated over the 12 test clips
  data/ped2/ped2.mat                           same labels in the .mat format video_dataset.py reads
  data/ped2/summary.json
Run:  .venv\Scripts\python scripts\stage1_prepare_ped2.py
"""
import json
import re
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np
import scipy.io as scio
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tao_ec.paths import DATA, PED2, PED2_RAW_DIR, PED2_RAW_TAR  # noqa: E402


def unpack():
    if PED2_RAW_DIR.exists():
        print(f"raw dataset already unpacked at {PED2_RAW_DIR}")
        return
    if not PED2_RAW_TAR.exists():
        sys.exit(f"missing {PED2_RAW_TAR}; download it first (see docs/ROADMAP.md stage 1)")
    print(f"unpacking {PED2_RAW_TAR.name} (Ped2 members only) ...")
    with tarfile.open(PED2_RAW_TAR) as tar:
        members = [m for m in tar.getmembers() if "/UCSDped2/" in m.name]
        tar.extractall(DATA, members=members)
    print(f"unpacked {len(members)} files")


def natural_key(p: Path):
    return int(re.sub(r"\D", "", p.stem) or 0)


def convert_split(split_raw: str, split_out: str):
    """Copy <Train|Test>NNN/*.tif -> frames/<NN>/<i>.jpg. Returns per-clip frame counts."""
    raw_root = PED2_RAW_DIR / split_raw
    clips = sorted([d for d in raw_root.iterdir() if d.is_dir() and not d.name.endswith("_gt")])
    out_root = PED2 / split_out / "frames"
    lengths = []
    for ci, clip in enumerate(tqdm(clips, desc=f"{split_raw} frames")):
        out_dir = out_root / f"{ci + 1:02d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        tifs = sorted(clip.glob("*.tif"), key=natural_key)
        for i, tif in enumerate(tifs):
            dst = out_dir / f"{i}.jpg"
            if not dst.exists():
                img = cv2.imread(str(tif), cv2.IMREAD_COLOR)   # Ped2 is greyscale; stored as 3-channel like TAO
                cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        lengths.append(len(tifs))
    return lengths


def convert_gt_masks():
    raw_root = PED2_RAW_DIR / "Test"
    gt_dirs = sorted([d for d in raw_root.iterdir() if d.is_dir() and d.name.endswith("_gt")])
    out_root = PED2 / "testing" / "gt_masks"
    counts = []
    for ci, gdir in enumerate(tqdm(gt_dirs, desc="Test gt masks")):
        out_dir = out_root / f"{ci + 1:02d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        bmps = sorted(gdir.glob("*.bmp"), key=natural_key)
        for i, bmp in enumerate(bmps):
            dst = out_dir / f"{i}.png"
            if not dst.exists():
                m = cv2.imread(str(bmp), cv2.IMREAD_GRAYSCALE)
                cv2.imwrite(str(dst), ((m > 0) * 255).astype(np.uint8))
        counts.append(len(bmps))
    return counts


def parse_frame_gt(test_lengths):
    """UCSDped2.m lists e.g.  TestVideoFile{end+1}.gt_frame = [61:180];  (1-based, inclusive)."""
    m_file = PED2_RAW_DIR / "Test" / "UCSDped2.m"
    text = m_file.read_text(errors="ignore")
    ranges = []
    for block in re.findall(r"gt_frame\s*=\s*\[([^\]]*)\]", text):
        ranges.append([(int(a), int(b)) for a, b in re.findall(r"(\d+)\s*:\s*(\d+)", block)])
    assert len(ranges) == len(test_lengths), f"{len(ranges)} gt entries vs {len(test_lengths)} clips"
    per_frame, mat_cells = [], np.empty(len(ranges), dtype=object)
    for ci, (segs, n) in enumerate(zip(ranges, test_lengths)):
        lab = np.zeros(n, dtype=np.int8)
        for a, b in segs:
            lab[a - 1:b] = 1
        per_frame.append(lab)
        mat_cells[ci] = np.array([[a for a, _ in segs], [b for _, b in segs]], dtype=np.float64)
    per_frame = np.concatenate(per_frame)
    np.save(PED2 / "test_frame_gt.npy", per_frame)
    scio.savemat(PED2 / "ped2.mat", {"gt": mat_cells})
    return ranges, per_frame


def main():
    unpack()
    PED2.mkdir(parents=True, exist_ok=True)
    train_len = convert_split("Train", "training")
    test_len = convert_split("Test", "testing")
    mask_len = convert_gt_masks()
    assert mask_len == test_len, f"mask counts {mask_len} != frame counts {test_len}"
    np.save(PED2 / "train_clip_lengths.npy", np.cumsum(train_len))
    np.save(PED2 / "test_clip_lengths.npy", np.cumsum(test_len))
    ranges, per_frame = parse_frame_gt(test_len)
    sample = cv2.imread(str(PED2 / "testing" / "frames" / "01" / "0.jpg"))
    summary = {
        "frame_size_hw": list(sample.shape[:2]),
        "train_clips": len(train_len), "train_frames": int(sum(train_len)), "train_clip_lengths": train_len,
        "test_clips": len(test_len), "test_frames": int(sum(test_len)), "test_clip_lengths": test_len,
        "test_anomalous_frames": int(per_frame.sum()),
        "test_gt_ranges_1based": ranges,
    }
    (PED2 / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("STAGE 1 DONE")


if __name__ == "__main__":
    main()
