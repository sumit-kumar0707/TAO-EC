"""Time each Stage-3 component on a few Ped2 frames (CPU) to choose the flow method."""
import sys, time
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tao_ec.paths import PED2
from tao_ec.features import ClipEncoder, DisFlow, RaftFlow, deep_features, velocity_features
boxes = np.load(PED2 / "ped2_bboxes_test.npy", allow_pickle=True)
frames = [cv2.imread(str(PED2 / "testing/frames/01" / f"{i}.jpg")) for i in range(6)]
print("torch threads", torch.get_num_threads())
for name, fn in (("DIS", DisFlow()), ("RAFT-small", RaftFlow())):
    fn(frames[0], frames[1])                                   # warm-up
    t = time.time(); flows = [fn(frames[i-1], frames[i]) for i in range(1, 6)]
    print(f"{name:<11} {(time.time()-t)/5:.3f} s/frame   mean|flow| {np.mean([np.abs(f).mean() for f in flows]):.3f}")
enc = ClipEncoder(); deep_features(enc, frames[0], boxes[0])
t = time.time(); [deep_features(enc, frames[i], boxes[i]) for i in range(1, 6)]
print(f"CLIP ViT-B/16  {(time.time()-t)/5:.3f} s/frame for ~{np.mean([len(boxes[i]) for i in range(1,6)]):.0f} crops")
t = time.time(); [velocity_features(flows[i-1], boxes[i]) for i in range(1, 6)]
print(f"velocity hist  {(time.time()-t)/5:.3f} s/frame")
