# The student

A fast simplifier trained on the frozen teacher (`BUDGET_LOOP_REFINE`). It reads only the
database: no query workloads and no Fréchet distances, apart from range boxes it samples from the
database with the test generator's shape and acceptance rule (`config.range`). Inference takes
about a second where the teacher takes minutes.

It splits the problem the way the teacher's ablation splits its gain: allocation first, then the
per-trajectory choice of points.

1. **Budgets (Stage 1).** An MLP maps 11 features to a decreasing log marginal-value curve per
   trajectory. Water-filling at one price gives budgets with the exact total. Training runs
   through the water-filling (bisection, then an implicit-function step for the gradient) so the
   curves reproduce the teacher's budgets at every training share at once; other shares come from
   the same curves.
2. **Points (Stage 2 + selector).** A selector (`submodular_solver.cpp`) inserts points greedily
   on a candidate pool by `w_geo * shape + w_wa * where-at + w_rng * range`, then polishes knots.
   An MLP picks the weights per trajectory as a mixture of presets. Picking a single preset, or
   adding RDP and SED as choices next to the presets, scored lower on the pseudo split.

## Labels

- Stage 1: the teacher's budgets at `student.train_shares`.
- Stage 2 (`student_tool fit-simplex`): at each trajectory's teacher budget, every preset's selector
  output is scored by the teacher's own per-trajectory value, `Objective::independent_value`
  against RDP partners at equal budgets: the score the teacher's value curves pick recipes by.
  The target is a softmax over presets of the fraction of the best preset's gain each one loses,
  divided by `tau`, weighted by how much value the choice decides. Stage 2 therefore learns the
  teacher's objective for point choice, not its exact points.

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
- `tau`: 0.003, selected on pseudo split 1001 (the real query pool never read) from
  {0.001, 0.003, 0.01, 0.03}, then frozen; J4 was flat across that range;
- Stage 1 training settings, the 11 features, the pool and sampler constants and the selector's
  shape mix (`150 m`, `35 m`, `0.5 / 0.3 / 0.2 / 0.4`): set during development on pseudo split
  1001. The shape mix matters: replacing it with the teacher's shape term cost about 0.04 J4.

## Evaluation rows (`student_tool eval`)

| Row | Budgets | Points |
|---|---|---|
| `RDP_a0`, `SED_a0` | equal | RDP, SED |
| `EQ+SEL_FIXED`, `EQ+SEL` | equal | selector, fixed preset / Stage 2 weights |
| `S1+RDP`, `S1+SEL_FIXED`, `STUDENT` | Stage 1 | RDP / fixed / Stage 2 |
| `TB+RDP`, `TB+SEL_FIXED`, `TB+SEL` | the teacher's | RDP / fixed / Stage 2 |
| `TEACHER_BUDGET_RDP` | teacher's `BUDGET_RDP` | RDP |
| `TEACHER_REFINE`, `TEACHER_ON_POOL` | the teacher's | the teacher's, and moved onto the pool |

`STUDENT` vs `TB+SEL` is the cost of predicted budgets, `TB+SEL` vs `TEACHER_REFINE` the
selector's ceiling, `*+SEL` vs `*+SEL_FIXED` what Stage 2 adds, `TEACHER_ON_POOL` vs
`TEACHER_REFINE` what the candidate pool costs. `_pool.csv` has the pool's share of points and
the share of the teacher's interior points inside it.

## Run

```bash
cmake --build build-release
cd student
# select tau on the pseudo split, then run the fresh seeds once with it
.venv/bin/python run_full_benchmark.py --root ../results/<select_dir> --seeds 42 \
    --pseudo-split 1001 --taus 0.001,0.003,0.01,0.03
.venv/bin/python run_full_benchmark.py --root ../results/<bench_dir> --taus <tau>
```

Use a fresh `--root` after code changes: finished steps are skipped by marker files. `--config`
points every step at another config.

## Files

| File | Contents |
|---|---|
| `range_sampler` | Sampled range boxes and per-trajectory uncovered lists |
| `features` | The 11 features |
| `candidate_pool` | The pool the selector chooses from, and `snap_to_pool` |
| `submodular_solver` | The selector |
| `student_model` | Model file, both MLPs, water-filling |
| `student` | `Context` and the inference steps |
| `apps/student_tool.cpp` | export, fit-simplex, eval |
| `student/train_student.py`, `student/run_full_benchmark.py` | Training and the benchmark |
