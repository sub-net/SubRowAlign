# SubRowAlign

SubRowAlign is a `#![no_std]` + `alloc` Rust library for orchards and row crops. It aligns detected tree and plant stems to surveyed planting-row slots across seasons, replants, missing trees, and degraded GNSS.

- **Canonical repository:** <https://git.exil.es/algo/SubRowAlign>

## Crates

- **`sub-rowalign-core`** (`sub_rowalign_core`): `#![no_std]` + `alloc` library with `#![forbid(unsafe_code)]`. It runs in pure Rust with `libm` and avoids heavy math or machine-learning crates.

- **`sub-rowalign-cli`** (`sub-rowalign`): command-line tool for `simulate`, `align`, `localize`, `verify`, and `bench`.

- **`sub-rowalign-ffi`** (`libsub_rowalign`): panic-safe C99 FFI shared and static libraries (`cdylib` + `staticlib` + `rlib`). It ships `include/sub_rowalign.h`, ELF SONAME `libsub_rowalign.so.0`, and pkg-config metadata.

- **`sub-rowalign-wasm`** (`sub_rowalign_wasm`): `wasm-bindgen` JSON bindings backed by the `no_std` core for browser debugging.

- **`benchmarks/`** (`sub-rowalign-compare`): standalone comparative suite outside the root workspace. It compares `SubRowAlign` against `kiddo`, `nalgebra`, `pathfinding`, `dtw_rs`, and naive particle filters.

## Coordinate Frame

All registration runs in a right-handed local metric ENU frame `(x_east_m, y_north_m)`. Core math never uses raw WGS84 degrees.

For each planting row polyline `P_0 .. P_{k-1}` ordered from slot `0` to slot `N-1`:

- **`along_track_m` (`s`):** cumulative arc-length along the row polyline from `P_0`. Values start at `0` and increase with slot index.

- **`cross_track_m` (`n`):** signed perpendicular distance to the row centerline. Positive values lie left of travel vector `t = (dx, dy) / ||(dx, dy)||`, where `n = -t_y * (x - p_x) + t_x * (y - p_y)`.

## Four-Stage Pipeline

1. **Stage 1: 1D and 2D RANSAC.** The solver estimates coarse along-track RTK bias (`±0.5 m` to `±3.0 m`) and heading skew (`±3°`). Single-row runs use 1D RANSAC. Multi-row runs use 2D SE(2) Kabsch RANSAC with trimmed least-squares refinement.

2. **Stage 2: Cascade-graph association.** Based on Tree-SLAM (`arxiv:2507.12093`), the solver builds a k-NN spatial graph (`k = 4`, `max_edge_m = 4.0 m`). It scores pairs by Euclidean gate, neighbor-edge consistency across 1 to 3 missing trees, and optional trunk-caliper match.

3. **Stage 3: Monotonic sequence alignment.** A gap-penalized Needleman-Wunsch / modified DTW matrix maps detections to slots 1-to-1. Explicit skip states handle missing trees and false-positive posts without cascade shifts. Each match reports `margin_to_next_m` and flags sharp caliper drops as `SuspectedReplant`.

4. **Stage 4: Online trunk-width particle filter.** Based on SeeTree (`arxiv:2504.10764`), `SeeTreeFilter` tracks `N_p` deterministic particles (`SplitMix64`, default `512`). Motion updates accept odometry `(ds_m, dtheta_rad)` and track through headland U-turns. Measurement updates score trunk positions and calipers against a spatial grid hash with a Huber floor and systematic resampling.

## Research References

- **Tree-SLAM (`arxiv:2507.12093`, 2025):** Rapado-Rincon and Kootstra, *Tree-SLAM: semantic object SLAM for efficient mapping of individual trees in orchards*. Field tests report 99.0% recall in leafless pear (0.18 m mean error) and 85.4% in leafed pear. Leafless apple reaches 84.6% recall against a 44.6% baseline.

- **SeeTree (`arxiv:2504.10764`, 2025):** Brown, Grimm, and Davidson, *SeeTree: A modular, open-source system for tree detection and orchard localization*. Field tests report 99% convergence across 800 trials and 99% headland tracking across 860 trials. Trunk width cut convergence distance by 45% and error by 31%.

## Benchmarks

All numbers below come from single-core release builds (`lto = "thin"`, `codegen-units = 1`) on the Linux `x86_64` CI runner at commit `66da7ea`. All methods run on the same seeded datasets.

Reproduce the full suite:

```bash
cargo run --locked --release -p sub-rowalign-cli -- bench --check-gates
cargo run --locked --release --manifest-path benchmarks/Cargo.toml
```

### Tuning Gains (`sub-rowalign bench`)

| Benchmark | Baseline (`25075dc`) | Tuned (`66da7ea`) | Throughput | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Batch (`align_row`, 18,892 slots / 100 rows) | 77.25 ms | 13.96 ms (p95 17.15 ms) | 1,352,937 slots/s | 5.53x |
| Batch (`RowAlignWorkspace`, 18,892 slots) | 77.25 ms | 13.72 ms (p95 13.85 ms) | 1,377,409 slots/s | 5.63x |
| Online `SeeTreeFilter` (512p x 8 trunks) | 0.4327 ms/step | 0.1749 ms/step (p95 0.1880 ms) | 5,717 steps/s | 2.47x |

### Full-Orchard Batch Speed (18,892 Slots, 100 Rows)

| Method | Median (ms) | Throughput | Batch F1 | Relative Time |
| --- | ---: | ---: | ---: | ---: |
| `SubRowAlign (workspace)` | **11.98** | **1,576,828 slots/s** | **100.00%** | **0.97x** |
| `SubRowAlign` | **12.35** | **1,530,286 slots/s** | **100.00%** | **1.00x** |
| `nalgebra` SVD-ICP | 12.24 | 1,543,362 slots/s | 20.07% | 0.99x |
| `dtw_rs` Standard DTW | 23.50 | 803,907 slots/s | 16.74% | 1.90x |
| `kiddo` ICP | 26.53 | 711,987 slots/s | 20.07% | 2.15x |
| `pathfinding` Hungarian (shift-comp) | 225.95 | 83,610 slots/s | 17.03% | 18.30x |
| `pathfinding` Hungarian (raw) | 845.60 | 22,342 slots/s | 0.00% | 68.49x |
| `kiddo` NN (no alignment) | 3.54 | 5,334,256 slots/s | 0.00% | 0.29x |

### Batch Accuracy Across Scenarios

- `clean_0.9m`: 1,000 slots, 0.9 m spacing, low noise (±0.05 m), 0.3 m bias.
- `gap_stress_0.9m`: 1,000 slots, 15% missing (3-tree gaps), 10% spurious posts, ±1.8 m bias, ±0.12 m jitter, ±2° skew.
- `torture_5gap_drift`: 1,000 slots on curved rows, 20% missing (5-tree gaps), 18% spurious posts, ±2.8 m bias, ±0.15 m jitter, ±3° skew.
- `replant_caliper`: 300 slots, 10 replants with 50% caliper drop, ±1.5 m bias, ±1.5° skew.

| Method | `clean_0.9m` F1 | `gap_stress_0.9m` F1 (shifts) | `torture_5gap_drift` F1 (shifts) | `replant_caliper` F1 (replants) |
| --- | ---: | ---: | ---: | ---: |
| `SubRowAlign` | **100.00%** (0.78 ms) | **100.00% (0)** (0.96 ms) | **100.00% (0)** (1.18 ms) | **100.00% (10/10)** (0.25 ms) |
| `nalgebra` SVD-ICP | 100.00% (0.53 ms) | 0.00% (10) | 39.95% (6) | 0.00% (n/a) |
| `kiddo` ICP | 100.00% (1.13 ms) | 0.00% (10) | 39.95% (6) | 0.00% (n/a) |
| `pathfinding` Hungarian (shift-comp) | 100.00% (2.63 ms) | 0.00% (10) | 35.96% (7) | 0.00% (n/a) |
| `dtw_rs` Standard DTW | 100.00% (1.40 ms) | 0.00% (10) | 34.89% (8) | 0.00% (n/a) |
| `pathfinding` Hungarian (raw) | 100.00% (3.24 ms) | 0.00% (10) | 0.00% (10) | 0.00% (n/a) |
| `kiddo` NN | 100.00% (0.38 ms) | 0.00% (10) | 0.00% (10) | 0.00% (n/a) |

### Online Particle Filter Accuracy and Speed (1,134-Slot Map)

| Method | Conv. (100 trials) | Mean RMSE | U-Turns | 512p x 8t (steps/s) | 4,096p x 8t (steps/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `SubRowAlign::SeeTreeFilter` | **100/100 (100.0%)** | **0.016 m** | **10/10** | **0.1677 ms (5,962/s, 42.8x)** | **1.2098 ms (827/s, 47.2x)** |
| Pos-Only PF (grid, no caliper) | 65/100 (65.0%) | 0.474 m | n/a | 0.1644 ms (6,083/s, 43.6x) | 1.0439 ms (958/s, 54.7x) |
| Naive Brute-Force PF (no grid) | 63/100 (63.0%) | 0.527 m | n/a | 7.1764 ms (139/s, 1.0x) | 57.0795 ms (18/s, 1.0x) |

Single-core CPU execution runs 4,096-particle wide-prior global localization at over 800 Hz without a GPU.

## CLI Quick Start

Build the CLI binary:

```bash
cargo build --release -p sub-rowalign-cli
```

Run the subcommands:

```bash
sub-rowalign simulate --out sample.json --rows 4 --slots-per-row 200 --spacing 0.9 --seed 42
sub-rowalign align --input sample.json --out aligned.json
sub-rowalign localize --input sample.json --out trajectory.json
sub-rowalign verify
sub-rowalign bench --check-gates
```

- `simulate`: creates deterministic synthetic orchard datasets (JSON). Options set spacing, gaps, spurious posts, GNSS bias, jitter, heading skew, and replant caliper drops.

- `align`: reads catalog slots and detections JSON, runs `align_row`, and writes assignments, missing IDs, unmatched IDs, and residuals JSON.

- `localize`: runs `SeeTreeFilter` over odometry and trunk observations JSON, including headland turns, and writes the trajectory JSON.

- `verify`: runs the end-to-end synthetic accuracy suite (0.9 m gap stress, replant detection, and SeeTree U-turn trials). It exits non-zero if any gate fails.

- `bench`: times full-orchard alignment (18,892 slots across 100 rows, gate `< 35 ms`) for `align_row` and `RowAlignWorkspace`. It also times 512-particle filter steps with 8 trunks (gate `< 0.35 ms/step`), prints `p50`/`p95`/`min`/`max` and throughput, and enforces both gates with `--check-gates`.

## C99 FFI

Build the shared and static libraries:

```bash
cargo build --release -p sub-rowalign-ffi
```

Link against `libsub_rowalign` via `pkg-config`:

```bash
cc -std=c99 -Wall -Wextra -Werror -pedantic my_app.c $(pkg-config --cflags --libs sub-rowalign) -o my_app
```

`crates/sub-rowalign-ffi/include/sub_rowalign.h` exposes flat `#[repr(C)]` structs (`SubPlantingSlot`, `SubTrunkDetection`, `SubAssignment`) and the opaque `SubSeeTreeFilter` handle. `packaging/smoke_c_ffi.c` compiles with `-std=c99 -Wall -Wextra -Werror -pedantic` and tests batch alignment and online filtering.

## WebAssembly

Check the browser target:

```bash
cargo check -p sub-rowalign-wasm --target wasm32-unknown-unknown
```

`sub-rowalign-wasm` exports `align_row_json` and `WasmSeeTreeFilter` (with `step_particle_filter`) for browser inspection of residuals and particle clouds.

## Debian Packages

Run `packaging/build-debs.sh --out-dir dist` after a release build. It creates three Debian packages and `SHA256SUMS`:

- **`sub-rowalign`**: `/usr/bin/sub-rowalign`

- **`libsubrowalign0`**: shared library `libsub_rowalign.so.0`

- **`libsubrowalign-dev`**: `sub_rowalign.h`, static library `libsub_rowalign.a`, development symlink, and `sub-rowalign.pc`

## License

MIT. See [LICENSE](LICENSE).
