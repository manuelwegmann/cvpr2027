"""Stage 3 for WEIGHT + ACTIVATION quantization — probe the grid, write tables and figures.

    python -m rsqr_eval.analyze --features runs/<replicate>/grid/features.npz \
        --fit-features runs/<replicate>/grid_val/features.npz \
        --conditions runs/pillar0_seeds/conditions.json --out runs/<replicate>/grid/report

**The probe (METHOD D4, decided 2026-11-11): fit on official val, scored on official
test.** `--features` are the test features (`extract --feature-set holdout`), `--fit-features`
the val features of the same grid (`extract --feature-set val`, same split_id, same cells).
Per (model, cell, condition), `-1` labels are masked on each side; C is chosen by stratified
5-fold cross-validation inside val repeated 5 times (the highest mean AUROC over the 25
held-out folds; folds shared across every cell), the probe is refit on all of val and scored
once on test. That test AUROC is the only estimator: the headline quantities, absolute
AUROC and signal retained are all on it. One fit and one score per cell, so there is no
per-repeat spread; the within-replicate interval is the condition bootstrap.

One entry point per job type. This one covers grids where both weights and activations are
quantized (`w4a4`, `w3a4`, ...); accuracy-metric benchmarks go through `analyze_cls`. They
differ in their config ordering, their endpoint, and what their captions have to warn a
reader about — enough that a single script branching on all of that is how weight-only
configs came to be dropped from a table without a word. Everything they share lives in
`_analysis.py`.

**Conditions are frozen, not selected** (METHOD A5): chosen by label count alone. Selection
on teacher FP AUROC measured on these same scans would make the teacher's baseline and the
selection criterion the same number, biasing every teacher-vs-student difference upward,
so there is no such option. `--figure-conditions` can draw figure 1 over a subset as well,
with the full list alongside as the unbiased reference; by default figure 1 is drawn once,
over the full list.

**Floor nets** (METHOD D6) stamped by extract as `floor_models` are probed at fp and enter
only through signal retained (signal_retained.csv); they are never students.

Three figures, the same three every job type produces:

  fig1_auroc.png      mean probe AUROC across the config grid
  fig2_did.png        difference-in-differences against the teacher, per config
  fig3_fidelity.png   centred cosine to TEACHER full-precision features

The endpoint statistics are on by default (`--no-stats` for a quick look): both D5
endpoints -- DiD and the quantized gap -- at the primary (`--endpoint-config`, w4a4) and
secondary (`--secondary-config`, w3a4) cells and, as descriptive rows, at every other
quantized cell, with condition-bootstrap CIs and the conditions won (no p-values, METHOD D5
2026-11-09). The same numbers go to endpoints.csv (estimator "val_fit") for the
cross-replicate report. test_scores.npz keeps every probe's decision scores on the test
scans, with the test labels.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr_eval import _analysis                              # noqa: E402
# Re-exported: the stage function the integration tests drive directly, importable from
# here before the split.
from rsqr_eval._analysis import probe_grid                   # noqa: E402,F401

# Grouped by ACTIVATION bits, then weight bits. Activation precision is what drives
# degradation on these towers — w4a8 cost the CT-CLIP teacher ~0.00 while w8a4 cost ~0.03 —
# so this ordering reads as a staircase. Ordering by nominal "severity" interleaves the two
# axes and manufactures a zigzag that looks like noise but is an artifact of the axis.
CONFIG_ORDER = ["fp", "w8a8", "w4a8", "w2a8", "w6a6", "w8a4", "w4a4", "w3a4", "w2a4",
                "w4a3", "w3a3", "w4a2", "w2a2"]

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
