# SubRowAlign

SubRowAlign is a `#![no_std]` + `alloc` Rust library for orchards and row crops. It aligns detected tree and plant stems to surveyed planting-row slots across seasons, replants, missing trees, and degraded GNSS.

- **Canonical repository:** <https://git.exil.es/algo/SubRowAlign>

## Crates

- **`sub-rowalign-core`** (`sub_rowalign_core`): `#![no_std]` + `alloc` library with `#![forbid(unsafe_code)]`. It runs in pure Rust with `libm` and avoids heavy math or machine-learning crates.

- **`sub-rowalign-cli`** (`sub-rowalign`): command-line tool for `simulate`, `align`, `localize`, `verify`, and `bench`.

- **`sub-rowalign-ffi`** (`libsub_rowalign`): panic-safe C99 FFI shared and static libraries (`cdylib` + `staticlib` + `rlib`). It ships `include/sub_rowalign.h`, ELF SONAME `libsub_rowalign.so.0`, and pkg-config metadata.

- **`sub-rowalign-wasm`** (`sub_rowalign_wasm`): `wasm-bindgen` JSON bindings backed by the `no_std` core for browser debugging.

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

- **Tree-SLAM (`arxiv:2507.12093`, 2025):** Rapado-Rincon and Kootstra, *Tree-SLAM: semantic object SLAM for efficient mapping of individual trees in orchards*.

- **SeeTree (`arxiv:2504.10764`, 2025):** Brown, Grimm, and Davidson, *SeeTree: A modular, open-source system for tree detection and orchard localization*.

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

- `bench`: times full-orchard registration (18,892 slots across 100 rows, gate `< 150 ms`) and particle filter steps (512 particles, 8 trunks, gate `< 1.0 ms/step`). Pass `--check-gates` in CI to enforce both limits.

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
