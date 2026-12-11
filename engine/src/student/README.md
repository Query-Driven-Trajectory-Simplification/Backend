# The student

A fast simplifier trained on the frozen teacher (`BUDGET_LOOP_REFINE`). It reads only the
database: no query workloads and no Fréchet distances, apart from range boxes it samples from the
database with the test generator's shape and acceptance rule (`config.range`). Inference takes
about a second where the teacher takes minutes.

It splits the problem the way the teacher's ablation splits its gain: allocation first, then the
per-trajectory choice of points.

1. **Budgets (Stage 1).** An MLP maps 15 features to a decreasing log marginal-value curve per
   trajectory. Training jointly learns one cutoff price per training share with standard
   backpropagation so the curves reproduce the teacher's budgets at every training share at once.
   At inference time, binary search (`water_filling.cpp`) finds the single price that hits any
   target budget exactly, including unseen shares.
2. **Points (Stage 2 + selector).** A selector (`point_selection/pool_selector.cpp`) inserts points greedily
   on a candidate pool by `w_geo * shape + w_where * where + w_rng * range`, then polishes knots.
   An MLP picks the weights per trajectory as a mixture of presets. Picking a single preset, or
   adding RDP and SED as choices next to the presets, scored lower on the pseudo split.

## Labels

- Stage 1: the teacher's budgets at `student.train_shares`.
- Stage 2 (`student_tool score-presets`): at each trajectory's teacher budget, every preset's
  selector output is scored by the teacher's own per-trajectory value,
  `Objective::independent_value` against the teacher's kept sets as partners. Range F1 has
  diminishing returns per box, so the partners set what one trajectory's coverage is worth; the
  teacher's kept sets cover boxes about as well as the student's outputs do. Stage 2 is trained
  with cross-entropy on the highest-scoring preset (splitting exact ties uniformly), so it learns
  the teacher's objective for point choice rather than its exact points. Against RDP partners at
  equal budgets (the teacher's recipe-choice rule), as before 2026-11-29, the student weighted
  range more: on pseudo split 1001 range +0.014 and kNN −0.007 at 0.25 %, unseen similarity thresholds
  −0.002 to −0.005, J4 the same (+0.0005).

## Protocol

A seed's database `D` is halved into `half0` and `half1`. For each half the teacher is run on that
half alone, its labels exported and a model trained (`model_half0`, `model_half1`). Two evaluations
run from the same trained models:

- **Full-`D` out-of-fold (`student_tool eval-full` → `results_full.csv`):** `StudentInputs` are
  computed once on full `D` (or per half with `--per-half-inputs`), then `half0` is simplified
  with `model_half1` and `half1` with `model_half0`, with `total_budget(D, share)` split between
  the halves by interior point count (`B_0 = total_budget(half0, share)`, `B_1 = B − B_0`). The
  two halves are merged back into full `D` and scored with the exact same queries, endpoints-only
  floors, and total point budget as every full-`D` baseline (`RDP_a0`, `SED_a0`, `RDP_a1`,
  `SED_a1`, `RDP_GLOBAL`, `BU_PED_GLOBAL`, MLSimp, RL4QDTS, and the full-`D` teacher). No
  trajectory is simplified by a model that saw its labels.
- **Per-half (`student_tool eval` → `results.csv`):** each model is also evaluated on the other
  half as a database of its own against the teacher run on that half, so `TB+*` ceilings and
  full-`D` vs per-half consistency can be checked directly.

Knobs:
- presets: a factor-4 log grid of `w_geo` and `w_rng` with `w_where = 1`, fixed in advance;
- the fixed-weight baseline: the preset with the highest total label score, chosen from labels;
- `student.rb_passes` (2): the selector's knot-polish passes; its where probes per trajectory
  follow `where.probes_per_trajectory` (128), in labels and inference alike. 4 passes gained
  nothing on pseudo split 1001; 128 probes against 64 gained +0.004 to +0.006 where score at 1 to 2 %;
- Stage 1 training settings, the 15 features, and the pool and sampler constants: set during
  development on pseudo split 1001. The selector's shape term is the mean plus max perpendicular
  error normalized by `max_tolerance_m`. It stays linear in the deviation: on pseudo split 1001,
  the teacher's ramped shape term cost about 0.04 J4 against the earlier linear mix.

## In the pipeline and frontend export

- `student.model`: one model scores `STUDENT_<share>pct` on the whole database in `pipeline`. Not
  held out. With `export_results`, `pipeline` writes `student_trajectories_<share>pct.parquet`
  (`held_out=false`) and copies `<model>.training.csv` and `<model>.heldout.csv` to
  `student_training.csv` and `student_heldout.csv`.
- `student_tool eval-full --export-dir <dir>` exports full-`D` workloads, held-out
  `STUDENT_<share>pct` trajectories/results/scores, full-`D`
  `student_trajectories_<share>pct.parquet` (`held_out=true`), and `student_training_half{0,1}.csv`
  (plus `student_training.csv` if not already present).
- `student_tool eval --export-dir <dir>` writes `student_heldout_<half>_<share>pct.parquet`, and
  `student_tool export --export-dir <dir>` writes the per-half teacher trace.

## Evaluation rows (`student_tool eval`)

| Row | Budgets | Points |
|---|---|---|
| `RDP_a0`, `SED_a0` | equal | RDP, SED |
| `EQ+SEL_FIXED`, `EQ+SEL` | equal | selector, fixed preset / Stage 2 weights |
| `S1+RDP`, `S1+SEL_FIXED`, `STUDENT` | Stage 1 | RDP / fixed / Stage 2 |
| `TB+RDP`, `TB+SEL_FIXED`, `TB+SEL` | the teacher's | RDP / fixed / Stage 2 |
| `TEACHER_BUDGET_RDP` | teacher's `BUDGET_RDP` | RDP |
| `TEACHER_REFINE` | the teacher's | the teacher's |

`STUDENT` vs `TB+SEL` is the cost of predicted budgets, `TB+SEL` vs `TEACHER_REFINE` the
selector's ceiling, `*+SEL` vs `*+SEL_FIXED` what Stage 2 adds. `_pool.csv` has the pool's share
of points and the share of the teacher's interior points inside it. The pool holds about 57 % of
those points but costs the teacher only 0.003 J4 at every share: moving each of its points to the
nearest pool point (5 seeds, 2026-11-29, a row removed since).

## Run

```bash
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release
cd student
# develop on the pseudo split, then run the fresh seeds once
.venv/bin/python run_full_benchmark.py --root ../results/<dev_dir> --seeds 42 --pseudo-split 1001
.venv/bin/python run_full_benchmark.py --root ../results/<bench_dir>
```

Use a fresh `--root` after code changes: finished steps are skipped by marker files. Results go to
`<root>/results_full.csv`, `<root>/results.csv`, `<root>/results_pool.csv`, and
`<root>/timings.csv` (plus `results_full_range_robustness.csv` when `--range-robustness` is
passed). `--export-dir <dir>` exports frontend Parquet workloads, traces, and held-out student
results per seed. `--config` points every step at another config; `--tool` at a pinned copy of
`student_tool`, so the build can change while a run is going.

## Files

| File | Contents |
|---|---|
| `engine/src/student/range_sampler.cpp` | Sampled range boxes and per-trajectory uncovered lists |
| `engine/src/student/features.cpp` | The 15 features |
| `engine/src/student/candidate_pool.cpp` | The pool the selector chooses from |
| `engine/src/student/point_selection/pool_selector.cpp` | The selector: `SelectionState`, greedy insertion, knot polish, `select_on_pool` |
| `engine/src/student/point_selection/prepared_pool.cpp` | `PoolScoringInputs` and `prepare_pool`: arc lengths, where probes and the range coverage model |
| `engine/src/student/point_selection/segment_scores.cpp` | `SegmentScores` of the segment between two knots (`detail`, internal) |
| `engine/src/student/point_selection/point_selection.cpp` | The selector applied to every trajectory (`select_points`) |
| `engine/src/student/student_model.cpp` | Model file loading and Stage 1 / Stage 2 MLP inference (`predict_marginal_curves`, `predict_selector_weights`) |
| `engine/src/student/water_filling.cpp` | Stage 1 budgets from the curves: one price, then whole points |
| `engine/src/student/student.cpp` | `StudentInputs`, `build_student_inputs`, `predict_budgets`, and `simplify_database` |
| `engine/apps/student_tool.cpp` | `export`, `score-presets`, `eval`, and `eval-full` subcommands |
| `student/train_student.py` | Training: loads the export, runs both stages, writes the model |
| `student/stage1.py`, `student/stage2.py` | Each stage's network and training |
| `student/model_file.py`, `student/common.py` | The model file; shared MLP helpers and training hyperparameters |
| `student/run_full_benchmark.py` | The benchmark |
