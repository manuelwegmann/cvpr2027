"""Stage 3 for WEIGHT + ACTIVATION quantization — probe the grid, write tables and figures.

    python -m rsqr_eval.analyze --features runs/pillar0_paper/grid/features.npz \
        --endpoint-config w4a4 --stats \
        --out runs/pillar0_paper/grid/report --submit

One entry point per job type. This one covers grids where both weights and activations are
quantized (`w4a4`, `w2a4`, ...); weight-only grids go through `analyze_wonly`, and
accuracy-metric benchmarks through `analyze_cls`. They differ in their config ordering,
their endpoint, and what their captions have to warn a reader about — enough that a single
script branching on all three is how weight-only configs came to be dropped from a table
without a word. Everything they share lives in `_analysis.py`.

**Conditions are frozen, not selected.** `--conditions` defaults to the 15-condition primary
list of PROTOCOL.md §4, chosen by label count alone. Selection on teacher FP AUROC measured
on these same scans would make the teacher's baseline and the selection criterion the same
number, biasing every teacher-vs-student difference upward; `--conditions auto` still does
it, for diagnostics, and says so. Figure 1 is additionally drawn over the 8-condition
descriptive subset, with the full 15 alongside as the unbiased reference.

Three figures, the same three every job type produces:

  fig1_auroc.png      mean probe AUROC across the config grid
  fig2_did.png        difference-in-differences against the teacher, per config
  fig3_fidelity.png   centred cosine to TEACHER full-precision features

`--stats` adds bootstrap CIs and exact paired tests from the stored out-of-fold scores,
without refitting anything.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr_eval import _analysis                              # noqa: E402
# Re-exported: these are the stage functions the integration tests drive directly, and they
# were importable from here before the split.
from rsqr_eval._analysis import probe_grid, select_conditions  # noqa: E402,F401

# Grouped by ACTIVATION bits, then weight bits. Activation precision is what drives
# degradation on these towers — w4a8 cost the CT-CLIP teacher ~0.00 while w8a4 cost ~0.03 —
# so this ordering reads as a staircase. Ordering by nominal "severity" interleaves the two
# axes and manufactures a zigzag that looks like noise but is an artifact of the axis.
CONFIG_ORDER = ["fp", "w8a8", "w4a8", "w2a8", "w6a6", "w8a4", "w4a4", "w3a4", "w2a4",
                "w4a3", "w4a2", "w2a2"]

CAPTION = ("PTQ: per-output-channel symmetric weights. The activation clip is searched per "
           "model and per config over min-max / MSE / percentile, scored by cosine to that "
           "model's own FP features on a held-in dev split — never on test data.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    _analysis.add_common_args(ap, endpoint="w4a4")
    args = ap.parse_args()
    _analysis.run(args, stage="analyze", config_order=CONFIG_ORDER,
                  label="weight + activation", caption_ptq=CAPTION)


if __name__ == "__main__":
    main()
