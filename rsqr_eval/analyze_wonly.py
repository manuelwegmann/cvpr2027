"""Stage 3 for WEIGHT-ONLY quantization — probe the grid, write tables and figures.

    python -m rsqr_eval.analyze_wonly \
        --features runs/pillar0_paper/wonly_w2-8/features.npz \
        --features runs/pillar0_paper/wonly_w8/features.npz \
        --endpoint-config w2afp --stats \
        --out runs/pillar0_paper/wonly/report --submit

Separate from `analyze` because a weight-only grid is a different axis, not a subset of the
w+a one. Two concrete consequences, either of which silently corrupts a report if the two
share a script:

  * **Config ordering is also the column filter.** `analyze.CONFIG_ORDER` contains no
    `w8afp`/`w4afp`/`w2afp`, so a weight-only run through it keeps a single `fp` column and
    an empty drop table — and exits 0. `run()` now refuses on an unknown config rather than
    dropping it, but the right fix is that each job type declares its own order.
  * **The endpoint differs.** `w4afp` barely moves the Pillar-0 teacher (centred cosine
    0.911, variance kept 0.908), so a difference-in-differences there is a near-guaranteed
    null. `w2afp` is where the teacher collapses (0.161 / 0.034) and where there is anything
    to measure, so it is the default here.

**Two feature files, one teacher.** Each weight-only student was extracted in its own job,
and each job re-extracted the teacher. `--features` is repeatable and merges them, but only
after asserting the teacher cells are bitwise equal — verified 0.000e+00 across all four
configs for the Pillar-0 pair. Merging files whose teachers disagree would average two
different baselines into one line and call it a comparison, so the mismatch is fatal rather
than a warning. Note this is a real risk and not a theoretical one: low-bit features are not
bitwise reproducible across GPU architectures, and an A100 and an L40S differ by ~1e-4 at FP.

**Read `effective_rank` alongside any win here.** `s_wonly_w2-8` at `w2afp` recovers centred
cosine to 0.364 but its effective rank drops to 2.95, just above the collapse detector's 2.0
floor. A representation can score well on cosine while having collapsed onto a few
directions, so that cell needs the rank column read next to it, not a headline on its own.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsqr_eval import _analysis                              # noqa: E402

# Weights descend, activations stay full precision throughout — one axis, so the order is
# just decreasing weight precision and there is no interleaving to get wrong.
CONFIG_ORDER = ["fp", "w8afp", "w4afp", "w2afp"]

CAPTION = ("Weights only: per-output-channel symmetric quantization, activations left at "
           "full precision. The weight range is searched per model and per config over "
           "min-max / MSE / percentile, scored by cosine to that model's own FP features on "
           "a held-in dev split — never on test data.")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    _analysis.add_common_args(ap, endpoint="w2afp")
    args = ap.parse_args()
    _analysis.run(args, stage="analyze_wonly", config_order=CONFIG_ORDER,
                  label="weight-only", caption_ptq=CAPTION)


if __name__ == "__main__":
    main()
