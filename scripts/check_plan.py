"""Object/prompt counts of the robust-filtering planner on the Stage-5 pkl files, with and without id reuse."""
import pickle, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tao_ec.paths import OUTPUTS
from tao_ec.sam2_track import plan_prompts
run = sys.argv[1] if len(sys.argv) > 1 else "gt_tau1.5"
for c in range(1, 13):
    f = OUTPUTS / "anomalous_boxes" / "ped2" / run / f"video_segment_{c}" / f"video_segment_{c}_data.pkl"
    if not f.exists(): continue
    bd = pickle.load(open(f, "rb"))
    p0, n0 = plan_prompts(bd, reuse_ids=False); p1, n1 = plan_prompts(bd, reuse_ids=True)
    first = min((fi for fi, _, _ in p1), default=None)
    print(f"clip {c:02d}: prompt frames {len(bd):3d} | original: objects {n0} prompts {len(p0):3d} | reuse: objects {n1} prompts {len(p1):3d} | first prompt frame {first}")
