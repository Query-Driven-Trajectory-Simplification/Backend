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
   on a candidate pool by `w_geo * shape + w_wa * where-at + w_rng * range`, then polishes knots.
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
  range more: on pseudo split 1001 range +0.014 and kNN −0.007 at 0.25 %, unseen join thresholds
  −0.002 to −0.005, J4 the same (+0.0005).

## Protocol

A seed's database is halved. For each half the teacher is run on that half alone, its labels
exported and a model trained; the model is then applied to the other half as a database of its
own and compared with the teacher run there. Train and test databases have the same size and
density, which matters because kNN with fixed k and the database features depend on density.

Knobs:
- presets: a factor-4 log grid of `w_geo` and `w_rng` with `w_wa = 1`, fixed in advance;
- the fixed-weight baseline: the preset with the highest total label score, chosen from labels;
- `student.rb_passes` (2): the selector's knot-polish passes; its where-at probes per trajectory
  follow `where_at.probes_per_trajectory` (128), in labels and inference alike. 4 passes gained
  nothing on pseudo split 1001; 128 probes against 64 gained +0.004 to +0.006 where-at at 1 to 2 %;
- Stage 1 training settings, the 15 features, and the pool and sampler constants: set during
  development on pseudo split 1001. The selector's shape term is the mean plus max perpendicular
  error normalized by `max_tolerance_m`. It stays linear in the deviation: on pseudo split 1001,
  the teacher's ramped shape term cost about 0.04 J4 against the earlier linear mix.

## In the pipeline

Set `student.model` in the config to a trained model. The pipeline then scores `STUDENT_<share>pct`
at every budget share and, with `export_results`, writes `student_trajectories_<share>pct.parquet`
(each trajectory's predicted budget and selector weights). `train_student.py` writes the loss per
epoch of both stages to `<model>.training.csv`; the pipeline copies it to
`student_training.csv` in the export directory. The pipeline's database includes the half the
model was trained on, so these scores are not held out. For held-out scores, train one model per
half and evaluate each on the other half, appending to one CSV; save it as `<model>.heldout.csv`
and the pipeline copies it to `student_heldout.csv`. `--export-dir` is optional: with it, eval also
writes `student_heldout_<half>_<share>pct.parquet` (budget, teacher budget, weights) and
`student_heldout_kept_<half>_<share>pct.parquet` (kept points) for the half it ran on:

```
student_tool export --split half1 --seed 42 --out-dir <dir>/half1
student_tool eval --split half1 --seed 42 --model <model_half0> --teacher-dir <dir>/half1   --csv <model>.heldout.csv --export-dir <dir>/export
```

With `--export-dir`, eval also writes `student_curves_<half>.parquet` (each trajectory's Stage 1
curve) and `student_prices_<half>.parquet` (the price per share). `student_tool curves` writes only
these two, without the evaluation. With `--export-dir`, export also writes the teacher's trace for each share
(`teacher_curves_<half>_<share>pct.parquet` and the rest, as the pipeline does).

To score a held-out student in the pipeline, set `student.heldout_models` to the two models
(trained on half 0, then half 1). Each half is then simplified by the model trained on the other,
and both together are scored as `STUDENT_<share>pct`:

```
student_tool curves --split half0 --seed 42 --model <model_half1> --export-dir <dir>
"student": { "heldout_models": ["<model_half0>", "<model_half1>"] }
```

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
`<root>/results.csv` and `results_pool.csv`. `--config` points every step at another config;
`--tool` at a pinned copy of `student_tool`, so the build can change while a run is going.

## Files

| File | Contents |
|---|---|
| `engine/src/student/range_sampler.cpp` | Sampled range boxes and per-trajectory uncovered lists |
| `engine/src/student/features.cpp` | The 15 features |
| `engine/src/student/candidate_pool.cpp` | The pool the selector chooses from |
| `engine/src/student/point_selection/pool_selector.cpp` | The selector: `SelectionState`, greedy insertion, knot polish, `select_on_pool` |
| `engine/src/student/point_selection/prepared_pool.cpp` | `PoolScoringInputs` and `prepare_pool`: arc lengths, where-at probes and the range coverage model |
| `engine/src/student/point_selection/segment_scores.cpp` | `SegmentScores` of the segment between two knots (`detail`, internal) |
| `engine/src/student/point_selection/point_selection.cpp` | The selector applied to every trajectory (`select_points`) |
| `engine/src/student/student_model.cpp` | Model file loading and Stage 1 / Stage 2 MLP inference (`predict_marginal_curves`, `predict_selector_weights`) |
| `engine/src/student/water_filling.cpp` | Stage 1 budgets from the curves: one price, then whole points |
| `engine/src/student/student.cpp` | `StudentInputs`, `build_student_inputs`, `predict_budgets`, and `simplify_database` |
| `engine/apps/student_tool.cpp` | `export`, `score-presets`, and `eval` subcommands |
| `student/train_student.py` | Training: loads the export, runs both stages, writes the model |
| `student/stage1.py`, `student/stage2.py` | Each stage's network and training |
| `student/model_file.py`, `student/common.py` | The model file; shared MLP helpers and training hyperparameters |
| `student/run_full_benchmark.py` | The benchmark |
