"""Central path configuration. Every script imports from here, so nothing is hard-coded elsewhere."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # C:\Users\SUMIT\TAO-EC
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
CHECKPOINTS = ROOT / "checkpoints"
TAO_REPO = ROOT / "TAO"                                 # official code, read-only reference

# UCSD Ped2 in the layout the original TAO / AI-VAD scripts expect:
#   data/ped2/training/frames/01/0.jpg ...   data/ped2/testing/frames/01/0.jpg ...
#   data/ped2/testing/gt_masks/01/0.png      (pixel-level ground truth, test only)
#   data/ped2/{train,test}_clip_lengths.npy  (cumulative frame counts)
#   data/ped2/ped2.mat                       (frame-level ground truth, original format)
PED2 = DATA / "ped2"
PED2_RAW_TAR = DATA / "UCSD_Anomaly_Dataset.tar.gz"
PED2_RAW_DIR = DATA / "UCSD_Anomaly_Dataset.v1p2" / "UCSDped2"

for _p in (DATA, OUTPUTS, CHECKPOINTS):
    _p.mkdir(parents=True, exist_ok=True)
