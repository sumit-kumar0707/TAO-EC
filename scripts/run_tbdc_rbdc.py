"""Run the authors' compute_tbdc_rbdc.py unmodified, but with numpy.loadtxt forced to ndmin=2 so that a clip with a
single detection / single GT region does not crash their row iteration (IndexError: invalid index to scalar)."""
import functools
import runpy
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")                       # their script calls plt.show()
np.loadtxt = functools.partial(np.loadtxt, ndmin=2)
script = Path(__file__).resolve().parent.parent / "TAO" / "Benchmark_Metrics" / "object_level" / "compute_tbdc_rbdc.py"
sys.argv = [str(script)] + sys.argv[1:]
runpy.run_path(str(script), run_name="__main__")
