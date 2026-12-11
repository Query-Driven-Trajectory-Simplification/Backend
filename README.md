# Query-Driven Trajectory Simplification

C++ backend for simplifying GPS trajectories under a point budget and measuring how well the
simplified data still answers kNN, range, where and similarity queries.

## Requirements

- CMake 4.0+, Ninja and a C++23 compiler (Clang recommended)
- Apache Arrow + Parquet and nlohmann_json
- GoogleTest and magic_enum are downloaded automatically by CMake

**Windows (vcpkg):**

```sh
vcpkg install arrow[parquet] nlohmann-json --triplet x64-windows
```

**macOS (Homebrew):**

```sh
brew install cmake ninja apache-arrow nlohmann-json
```

## Build

```sh
# Windows
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_TOOLCHAIN_FILE=C:/vcpkg/scripts/buildsystems/vcpkg.cmake
# macOS
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release

cmake --build build
```

This produces `build/data_processing/convert`, `build/engine/run`, `build/engine/teacher_eval`, and `build/engine/student_tool`.

## Data

Data is not tracked by git. Download [GeoLife Trajectories 1.3](https://www.microsoft.com/en-us/download/details.aspx?id=52367)
and copy the contents of its `Data/` folder into `data/geolife_raw/`:

```
data/
├── geolife_raw/
│   ├── 000/Trajectory/*.plt
│   ├── 001/Trajectory/*.plt
│   └── ...
└── geolife.parquet        <- created by convert
```

Convert the raw files to a single filtered Parquet file ([convert.cpp](data_processing/apps/convert.cpp)):

```sh
./build/data_processing/convert data/geolife_raw data/geolife.parquet
```

## Run

Run from the repository root, since paths in the config are relative to it:

```sh
./build/engine/run engine/configs/geolife.json
```

Results are printed to stdout and, when `export_results` is `true`, exported as Parquet files under `export_dir`.

### Config

`data_path` is the only key without a default and must be set. Any other key can be left out,
and it then falls back to its default. [engine/configs/geolife.json](engine/configs/geolife.json) and
the files it includes configure the GeoLife experiments (optional keys like `teacher.extra_similarity_eps_m`
and `student.rb_passes` use their defaults unless specified). `include` lists files, relative to the
config, whose keys are added to it. A key may be set in only one file.

| Key | Meaning |
| --- | --- |
| `data_path` | Parquet file produced by `convert` |
| `export_results` | Whether to write simplified trajectories and query results to Parquet (`false` by default) |
| `export_dir` | Output directory when `export_results` is `true` |
| `seed` | Seed for all random sampling |
| `budget_shares` | Share of interior points to retain after reserving every endpoint: `B = 2T + round(share × (P − 2T))`. Report `B/P` for total retention |
| `split` | `type` (`Random` or `Time`) and `query_percentage` held out for queries |
| `algorithms` | Simplification algorithms to run: `RDP`, `SED`, `UNIFORM`, `RDP_GLOBAL`, `BOTTOM_UP_PED`, `BOTTOM_UP_DAD`, `BOTTOM_UP_PED_GLOBAL`. The global variants allocate the total budget by PED and run once per share, independently of `allocation_alphas` |
| `knn` | `k` and `query_count` (`0` = every trajectory in the query split) |
| `range` | Box size (m), time window (s) and sampling limits for range queries |
| `where` | Probes per trajectory and max time gap (s) between points to probe |
| `where_scoring` | Tolerance range (m) for the primary average-hit score, and the hit radius (m) for the within-radius diagnostic |
| `similarity` | Threshold `eps_m` (m) and `query_count` (`0` = every trajectory in the query split) for held-out similarity queries under continuous Fréchet distance. `score_eps_m` lists additional thresholds averaged into the combined score's similarity term |
| `allocation_alphas` | Allocation exponents to test: budgets follow size^α (`1` = size-proportional, `0` = equal). Exports for α ≠ 1 get an `_a<α>` suffix |
| `teacher` | Offline teacher settings (`enabled`, `cache_dir`, `arms`, `range_query_count`, `extra_similarity_eps_m`, `term_weights`) |
| `student` | Student training/selector settings (`rb_passes`, `train_shares`) |

`RDP_GLOBAL` is database-wide top-down PED: reserve endpoints, then repeatedly split the
segment with the largest perpendicular error anywhere in the database. It uses no query
workloads and receives exactly the same total point budget as the teacher.

`RDP` is per-trajectory top-down PED. `SED`, `BOTTOM_UP_PED` and `BOTTOM_UP_DAD` are bottom-up
min-max with that error (`selection/bottom_up.hpp`): start from every point and repeatedly drop
the point whose removal adds the least error. PED is the distance to the segment between the kept
neighbours, the same distance `RDP` and `RDP_GLOBAL` use, and DAD the largest heading change, as
MLSimp's evaluation code defines it.

`BOTTOM_UP_PED_GLOBAL` is database-wide bottom-up PED, the bottom-up counterpart of `RDP_GLOBAL`:
every trajectory is run down to its endpoints, and the removals are then merged across the
database cheapest first until the total budget is left. Removals in one trajectory never change
costs in another, so this equals one heap over the whole database. The classic baselines
Top-Down(E/W, PED), Bottom-Up(E/W, PED) and Bottom-Up(E, SED/DAD) are all covered.

Continuous kNN uses the same fixed millimetre-grid ranking in the evaluator and teacher tracker,
with ties resolved by database index. Teacher workload caches from earlier ranking versions are
rebuilt automatically. Recompute older kNN/J4 results when comparing runs across this change.

The teacher's range term uses macro F1 like J4. The loop tracks box coverage counts exactly;
independent choices and value curves use F1 marginal gains against fixed partners.

## Tests

```sh
ctest --test-dir build
```

## Project structure

```
data_processing/        Raw GeoLife -> Parquet
├── apps/convert.cpp    Entry point
├── readers/            .plt reader
└── filters/            Cleaning filters (bounding box, time gaps, duplicates, min size)

engine/                 Simplification and evaluation
├── apps/               CLI tools (run, teacher_eval, student_tool, teacher_stats.py)
├── configs/            Experiment configs
├── core/               Trajectory database, projection, interpolation
├── io/                 Parquet loading and workload/result export
├── split/              Database/query split
├── selection/          Simplification algorithms (RDP, SED, UNIFORM, Bottom-Up PED/DAD, global PED)
├── allocation/         Distributing the point budget across trajectories
├── query/              Query workload generation (kNN, range, where, similarity)
├── evaluator/          Scoring simplified data against the original
├── teacher/            Offline multi-query teacher solver
├── student/            Fast two-stage student inference and point selection
└── pipeline/           Config parsing and the end-to-end run

student/                Python training scripts for the student model
```

Module headers live in `include/backend/data/<module>/` or `include/backend/engine/<module>/`, with sources under `src/<module>/`.
