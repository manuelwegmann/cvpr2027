# shellcheck shell=bash
# The extraction of one Pillar-0 replicate's grid, in two jobs, then merge and analyze.
# Sourced (not run) by examples/pillar0_seeds.sh and examples/pillar0_seeds_extract.sh,
# after they define R, STUDENT, SLURM_FLAGS and submit(); D is the run folder.
#
# ── the jobs (METHOD A9, decided 2026-11-11; PROTOCOL §11) ──────────────────
#
#   seedxt_r<i>  teacher part: T* + the floor net(s) (METHOD D6: one, seed 0; fp only)
#                -> $RD/grid_parts/teacher/{grid,grid_val}
#                needs only T*, so it runs as soon as the fold is done, beside training
#   seedxs_r<i>  student part: the student only
#                -> $RD/grid_parts/$STUDENT/{grid,grid_val}            afterok train
#   seedm_r<i>   merge (CPU): rsqr_eval.merge_features per feature set
#                -> $RD/grid (test) and $RD/grid_val (val)             afterok both parts
#   seeda_r<i>   analyze (CPU): fit on grid_val, scored on grid        afterok merge
#
# Each part job runs two extractions back to back under the same ptq_split.json:
#   1. official test -> grid      (calibrates on calib, selects the PTQ policies on dev)
#   2. official val  -> grid_val  reusing the SAME calibration and policies: grid's
#                                 ptq_split.json, ptq_selected.json and calibration/ are
#                                 COPIED into grid_val, and extract runs --skip-selection
# Every model's calibration, policy search and features are computed per model, so they
# are the same whichever job the model is in (rsqr_eval/extract.py docstring). The merge
# recomputes the agreement statistics (METHOD D8), whose teacher-FP columns the student's
# job cannot fill, and writes a grid directory that reads exactly like a single job's
# (features, agreement.csv, ptq_selected.json, calibration/, ptq_split.json and an
# extract_provenance.json recording the common GPU). The parts must come from one GPU type:
# merge_features refuses parts from different ones, and analyze refuses val and test files
# from different ones. Every downstream path (analyze, pillar0_seeds_report.sh, the finetune
# chain) reads $RD/grid and $RD/grid_val as before.
#
# ── wall time (Gefion has no limit; defq defaults to 8 h, so a time is always passed) ──
#
# From ~1.1-1.3 s per fp32 Pillar-0 forward on an H100 (job 538837; every forward counted
# at that rate, quantized ones too). Per quantized model: E1 = 256 calib scans x 1 forward;
# E2 = 5 quantized cells x (10 candidates + 1 FP reference) x 256 dev scans = 14,080
# forwards (METHOD D2: 10 candidates since 2026-11-11). E3 = (cells of the job) forwards per
# scan over test (5,082) and val (5,018).
#   teacher job, 7 cells (teacher 6 + 1 floor net at fp, METHOD D6):
#     256 + 14,080 + 7 x 10,100 =  85,036 forwards = 26.0-30.7 h      default 64 h
#   student job, 6 cells:
#     256 + 14,080 + 6 x 10,100 =  74,936 forwards = 22.9-27.1 h      default 56 h
# i.e. about twice the upper estimate. The data loader (4 workers, ~15 s of CPU per scan,
# ~3.7 s a scan) is slower than the GPU only in E1, where it adds ~10 min.
# The student's share (~1 day) is all that follows training.
#
# ── knobs ───────────────────────────────────────────────────────────────────
#   CONFIGS=...                     default is the METHOD D3 grid
#   FLOOR=0                         leave out the floor net(s) (on by default, D6)
#   FLOOR_SEEDS="0"                 floor nets to extract, by seed (METHOD D6: one, seed 0;
#                                   e.g. "1 2" to add two later, merged in afterwards)
#   ANALYZE=0                       no analyze job
#   EXTRACT_TEACHER_TIME=HH:MM:SS   teacher part's wall time (default 64:00:00)
#   EXTRACT_STUDENT_TIME=HH:MM:SS   student part's wall time (default 56:00:00)
#
# RESUMABLE: a part whose grid/ and grid_val/ features both exist gets no job (the merge
# reuses it), and the merge skips a feature set whose merged features.npz already exists.

CONFIGS=${CONFIGS:-fp,w8a8,w6a6,w4a4,w3a4,w3a3}
FLOOR=${FLOOR:-1}
FLOOR_SEEDS=${FLOOR_SEEDS:-0}
ANALYZE=${ANALYZE:-1}
EXTRACT_TEACHER_TIME=${EXTRACT_TEACHER_TIME:-64:00:00}
EXTRACT_STUDENT_TIME=${EXTRACT_STUDENT_TIME:-56:00:00}
# extract: any bf16-capable GPU (the profile's "any" kind; on Gefion every card is an H100)
XT_RES=$($SLURM_FLAGS extract time=$EXTRACT_TEACHER_TIME)
XS_RES=$($SLURM_FLAGS extract time=$EXTRACT_STUDENT_TIME)
MERGE_RES=$($SLURM_FLAGS merge_features)
CPU_RES=$($SLURM_FLAGS analyze)

# part_complete DIR: both feature sets of an extract part exist
part_complete() { [ -f "$1/grid/features.npz" ] && [ -f "$1/grid_val/features.npz" ]; }

# Energy and emissions: ct() and the CARBON knobs (examples/lib/carbon.sh).
. "$R/examples/lib/carbon.sh"

# deps A B ...: the non-empty job ids, colon-joined (afterok:A:B)
deps() { local out="" j; for j in "$@"; do [ -n "$j" ] && out="${out:+$out:}$j"; done; echo "$out"; }

# queue_extraction REPLICATE RD TEACHER_DEP STUDENT_DEP
#   TEACHER_DEP: the fold job, or "" when T_star.pt exists
#   STUDENT_DEP: the train job, or "" when the student exists
queue_extraction() {
  local r=$1 rd=$2 dep_t=$3 dep_s=$4
  local pt=$rd/grid_parts/teacher ps=$rd/grid_parts/$STUDENT
  local ck_t="--ckpt teacher=$rd/T_star.pt"
  local ck_s="--ckpt $STUDENT=$rd/$STUDENT/checkpoint_best.pt"
  local s j_t="" j_s="" j_m dep_m
  # Floor nets: untrained, T*'s architecture (BatchNorm folded), extracted at fp only.
  if [ "$FLOOR" = 1 ]; then
    for s in $FLOOR_SEEDS; do ck_t="$ck_t --ckpt rand_s$s=random@$rd/T_star.pt#$s"; done
  fi

  # The copies (not symlinks) make each grid_val a self-contained record of the
  # calibration and policies its features used.
  if part_complete "$pt"; then
    echo "# r$r: reusing the teacher part $pt (no teacher extract job)" >&2
  else
    j_t=$(submit "seedxt_r$r" "$dep_t" "$XT_RES" \
      "$(ct r$r/seedxt)python -u -m rsqr_eval.extract --model pillar0 --split $rd/ptq_split.json \
$ck_t --configs $CONFIGS --feature-set holdout --out $pt/grid \
&& mkdir -p $pt/grid_val/calibration \
&& cp $pt/grid/ptq_split.json $pt/grid/ptq_selected.json $pt/grid_val/ \
&& cp -R $pt/grid/calibration/. $pt/grid_val/calibration/ \
&& $(ct r$r/seedxt)python -u -m rsqr_eval.extract --model pillar0 --split $rd/ptq_split.json \
$ck_t --configs $CONFIGS --skip-selection --feature-set val --out $pt/grid_val")
  fi
  if part_complete "$ps"; then
    echo "# r$r: reusing the student part $ps (no student extract job)" >&2
  else
    j_s=$(submit "seedxs_r$r" "$dep_s" "$XS_RES" \
      "$(ct r$r/seedxs)python -u -m rsqr_eval.extract --model pillar0 --split $rd/ptq_split.json \
$ck_s --configs $CONFIGS --feature-set holdout --out $ps/grid \
&& mkdir -p $ps/grid_val/calibration \
&& cp $ps/grid/ptq_split.json $ps/grid/ptq_selected.json $ps/grid_val/ \
&& cp -R $ps/grid/calibration/. $ps/grid_val/calibration/ \
&& $(ct r$r/seedxs)python -u -m rsqr_eval.extract --model pillar0 --split $rd/ptq_split.json \
$ck_s --configs $CONFIGS --skip-selection --feature-set val --out $ps/grid_val")
  fi

  # Test and val are merged separately; one already merged is left alone.
  dep_m=$(deps "$j_t" "$j_s")
  j_m=$(submit "seedm_r$r" "$dep_m" "$MERGE_RES" \
    "( [ -f $rd/grid/features.npz ] || $(ct r$r/seedm)python -u -m rsqr_eval.merge_features \
--into $pt/grid --add $ps/grid --out $rd/grid ) \
&& ( [ -f $rd/grid_val/features.npz ] || $(ct r$r/seedm)python -u -m rsqr_eval.merge_features \
--into $pt/grid_val --add $ps/grid_val --out $rd/grid_val )")

  if [ "$ANALYZE" = 1 ]; then
    submit "seeda_r$r" "$j_m" "$CPU_RES" \
      "$(ct r$r/seeda)python -u -m rsqr_eval.analyze --features $rd/grid/features.npz \
--fit-features $rd/grid_val/features.npz \
--conditions $D/conditions.json --out $rd/grid/report" >/dev/null
  fi
}
