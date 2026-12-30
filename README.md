# SubRowAlign

SubRowAlign is a `#![no_std]` + `alloc` Rust library for orchards and row crops. It aligns detected tree and plant stems to surveyed planting-row slots across seasons, replants, missing trees, and degraded GNSS.

- **Canonical repository:** <https://git.exil.es/algo/SubRowAlign>
- **GitHub mirror:** <https://github.com/sub-net/SubRowAlign> · **All Sub-Net OSS:** <https://github.com/sub-net>

## Crates

- **`sub-rowalign-core`** (`sub_rowalign_core`): default `#![no_std]` + `alloc` library with `#![forbid(unsafe_code)]`. It runs in pure Rust with `libm` and avoids heavy math or machine-learning crates. Opt-in `simd` adds AVX2+FMA, SSE4.1, NEON, and WASM SIMD128 kernels isolated in `src/simd.rs` (`active_simd_backend()`). Opt-in `std` adds zero-dependency multi-core `align_rows_parallel()` via `std::thread::scope`.

- **`sub-rowalign-cli`** (`sub-rowalign`): command-line tool for `simulate`, `align`, `localize`, `verify`, and `bench`. It enables `simd` and `std` by default.

- **`sub-rowalign-ffi`** (`libsub_rowalign`): panic-safe C99 FFI shared and static libraries (`cdylib` + `staticlib` + `rlib`) with `simd` and `std` enabled. It ships `include/sub_rowalign.h`, ELF SONAME `libsub_rowalign.so.0`, and pkg-config metadata.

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

All numbers below come from release builds (`lto = "thin"`, `codegen-units = 1`) on the Linux `x86_64` CI runner. SIMD and multi-core numbers come from commit `2d0eb0c` (`simd_backend=avx2+fma`). Scalar reference numbers come from baseline `25075dc` and scalar-tuned `66da7ea`. All methods run on the same seeded datasets.

Reproduce the full suite:

```bash
cargo run --locked --release -p sub-rowalign-cli -- bench --check-gates
cargo run --locked --release --manifest-path benchmarks/Cargo.toml
```

### Scalar to SIMD to Multi-Core Progression (`sub-rowalign bench`)

| Benchmark | Baseline (`25075dc`) | Scalar (`66da7ea`) | SIMD / Multi-Core (`2d0eb0c`, `avx2+fma`) | Throughput | Speedup vs Baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| Batch (`align_row`, 18,892 slots / 100 rows) | 77.25 ms | 13.96 ms | 12.25 ms (p95 18.44 ms) | 1,542,160 slots/s | 6.31x |
| Batch (`RowAlignWorkspace`, 18,892 slots) | 77.25 ms | 13.72 ms | 11.33 ms (p95 11.71 ms) | 1,666,857 slots/s | 6.82x |
| Batch (`align_rows_parallel`, 18,892 slots) | 77.25 ms | - | **3.76 ms** (p95 4.24 ms) | **5,027,542 slots/s** | **20.55x** |
| Online `SeeTreeFilter` (512p x 8 trunks) | 0.4327 ms/step | 0.1749 ms/step | 0.1178 ms/step (p95 0.1536 ms) | 8,486 steps/s | 3.67x |
| Online `SeeTreeFilter` (4,096p x 8 trunks) | - | - | 0.7225 ms/step (p95 0.8438 ms) | 1,384 steps/s | - |

Single-core stage profile for the 100-row batch (`2d0eb0c`): `frame=0.57 ms`, `project=0.61 ms`, `ransac=4.54 ms`, `transform=0.87 ms`, `graph=1.03 ms`, `dtw=3.63 ms`.

### Full-Orchard Batch Speed (18,892 Slots, 100 Rows)

| Method | Median (ms) | Throughput | Batch F1 | Relative Time |
| --- | ---: | ---: | ---: | ---: |
| `SubRowAlign (parallel)` | **3.64** | **5,187,280 slots/s** | **100.00%** | **0.33x** |
| `SubRowAlign (workspace)` | **10.50** | **1,798,983 slots/s** | **100.00%** | **0.94x** |
| `SubRowAlign` | **11.13** | **1,697,470 slots/s** | **100.00%** | **1.00x** |
| `kiddo` NN (no alignment) | 7.12 | 2,651,650 slots/s | 0.00% | 0.64x |
| `nalgebra` SVD-ICP | 17.44 | 1,083,310 slots/s | 20.07% | 1.57x |
| `dtw_rs` Standard DTW | 24.69 | 765,045 slots/s | 16.74% | 2.22x |
| `kiddo` ICP | 36.71 | 514,634 slots/s | 20.07% | 3.30x |
| `pathfinding` Hungarian (shift-comp) | 256.96 | 73,521 slots/s | 17.03% | 23.09x |
| `pathfinding` Hungarian (raw) | 1,103.88 | 17,114 slots/s | 0.00% | 99.18x |

Single-core `SubRowAlign (workspace)` runs 1.66x faster than `nalgebra` SVD-ICP at 100.00% F1. Multi-core `SubRowAlign (parallel)` runs 1.96x faster than raw `kiddo` nearest-neighbor lookup.

### Batch Accuracy Across Scenarios

- `clean_0.9m`: 1,000 slots, 0.9 m spacing, low noise (±0.05 m), 0.3 m bias.
- `gap_stress_0.9m`: 1,000 slots, 15% missing (3-tree gaps), 10% spurious posts, ±1.8 m bias, ±0.12 m jitter, ±2° skew.
- `torture_5gap_drift`: 1,000 slots on curved rows, 20% missing (5-tree gaps), 18% spurious posts, ±2.8 m bias, ±0.15 m jitter, ±3° skew.
- `replant_caliper`: 300 slots, 10 replants with 50% caliper drop, ±1.5 m bias, ±1.5° skew.

| Method | `clean_0.9m` F1 | `gap_stress_0.9m` F1 (shifts) | `torture_5gap_drift` F1 (shifts) | `replant_caliper` F1 (replants) |
| --- | ---: | ---: | ---: | ---: |
| `SubRowAlign` | **100.00%** (1.96 ms) | **100.00% (0)** (1.59 ms) | **100.00% (0)** (1.65 ms) | **100.00% (10/10)** (0.34 ms) |
| `nalgebra` SVD-ICP | 100.00% (1.14 ms) | 0.00% (10) (1.21 ms) | 39.95% (6) (0.68 ms) | 0.00% (n/a) (0.29 ms) |
| `kiddo` ICP | 100.00% (2.55 ms) | 0.00% (10) (2.55 ms) | 39.95% (6) (1.20 ms) | 0.00% (n/a) (0.55 ms) |
| `pathfinding` Hungarian (shift-comp) | 100.00% (5.12 ms) | 0.00% (10) (20.17 ms) | 35.96% (7) (51.51 ms) | 0.00% (n/a) (3.51 ms) |
| `dtw_rs` Standard DTW | 100.00% (2.94 ms) | 0.00% (10) (1.93 ms) | 34.89% (8) (1.89 ms) | 0.00% (n/a) (0.47 ms) |
| `pathfinding` Hungarian (raw) | 100.00% (7.08 ms) | 0.00% (10) (89.37 ms) | 0.00% (10) (96.10 ms) | 0.00% (n/a) (16.11 ms) |
| `kiddo` NN | 100.00% (0.96 ms) | 0.00% (10) (0.46 ms) | 0.00% (10) (0.30 ms) | 0.00% (n/a) (0.15 ms) |

### Online Particle Filter Accuracy and Speed (1,134-Slot Map)

| Method | Conv. (100 trials) | Mean RMSE | U-Turns | 512p x 8t (steps/s) | 4,096p x 8t (steps/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `SubRowAlign::SeeTreeFilter` (`avx2+fma`) | **100/100 (100.0%)** | **0.016 m** | **10/10** | **0.0759 ms (13,171/s, 71.2x)** | **0.6290 ms (1,590/s, 69.0x)** |
| `SubRowAlign::SeeTreeFilter` (scalar `66da7ea`) | 100/100 (100.0%) | 0.016 m | 10/10 | 0.1677 ms (5,962/s, 42.8x) | 1.2098 ms (827/s, 47.2x) |
| Pos-Only PF (grid, no caliper) | 64/100 (64.0%) | 0.478 m | 10/10 | 0.0660 ms (15,151/s, 81.9x) | 0.5947 ms (1,681/s, 72.9x) |
| Naive Brute-Force PF (no grid) | 63/100 (63.0%) | 0.527 m | 10/10 | 5.4057 ms (185/s, 1.0x) | 43.3719 ms (23/s, 1.0x) |

Particle-parallel AVX2+FMA cuts 512-particle latency by 2.21x and 4,096-particle latency by 1.92x over scalar `66da7ea`. Single-core CPU execution runs 4,096-particle wide-prior localization at 1,590 Hz without a GPU.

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

- `bench`: prints `simd_backend` and the per-stage profile. It times 18,892-slot alignment (gate `< 25 ms`) for `align_row`, `RowAlignWorkspace`, and `align_rows_parallel`. It also times `SeeTreeFilter` at 512 particles (gate `< 0.20 ms/step`) and 4,096 particles with 8 trunks. `--check-gates` enforces both latency gates.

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

MITNC-1.1 (`LicenseRef-MITNC-1.1`) — see [LICENSE](LICENSE).
