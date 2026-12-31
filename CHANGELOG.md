# Changelog

All notable changes to SubRowAlign are documented in this file.

## [0.1.2] - 2026-12-31

### Fixed
- **Release CI (`.forgejo/workflows/release-deb.yml`)**:
  - Aligned the `Mirror release and assets to GitHub` step `if:` gate (`success() && github.event_name == 'push' && github.ref_type == 'tag'`) with `Publish Forgejo Release and attach assets`, ensuring `workflow_dispatch` stays a build/verify dry-run and cannot mirror to GitHub while skipping Forgejo.
  - Published byte-identical Debian packages (`sub-rowalign`, `libsubrowalign0`, `libsubrowalign-dev`) and `SHA256SUMS` to both Forgejo and GitHub releases on tag push.

## [0.1.1] - 2026-12-30

Hardening release addressing all confirmed findings from the independent dual-model review (`gpt-6.3-astra` and `grok-4.7`).

### Fixed
- **Core registration & geometry (`sub-rowalign-core`)**:
  - Bent-row polyline projection at clamped interior vertices now reports signed Euclidean distance to the vertex instead of the infinite-line normal, closing the corridor-gate bypass at sharp bends while preserving outer-end tangent extrapolation.
  - `SeeTreeFilter` angle wrapping now uses bounded O(1) modular reduction instead of a loop that could hang on huge finite headings (e.g. `1e20` rad).
  - Enforced midpoint along-track `max_shift_m` checks on accepted, refined, and alias-adjusted SE(2) RANSAC models, and retried 1D RANSAC fallback when SE(2) fails after skipping the fast path.
  - Fixed inverted `.clamp(spacing_m, 40.0)` panic for valid rows with `spacing_m > 40.0`.
  - Capped effective `graph_knn` to prevent unbounded capacity reservations (OOM/abort on `u32::MAX`) and unified `<= max_edge^2` boundary comparisons across `k <= 4` and `k > 4` graph builders.
  - Updated DTW second-best margin calculation to account for mutually exclusive crossing edges.
  - Guarded `f64 -> f32` tolerance conversions against underflow to `0.0f32` (`0 * inf = NaN`).
- **SIMD & `SeeTreeFilter` (`sub-rowalign-core`)**:
  - Replaced vector-wide `any_hit` branching with per-lane hit masks across all four SIMD backends (AVX2+FMA, SSE4.1, NEON, WASM SIMD128) so missed sibling lanes never overwrite `outlier_nll_floor`.
  - Removed the 4-row per-particle vote cap by spilling 5th+ distinct observed rows into a reusable scratch buffer across scalar and SIMD paths.
  - Mapped external `row_id: u32` values into dense internal indices so `u32::MAX` never collides with the internal `NO_ROW` sentinel.
  - Handled `confidence == 0.0` as zero weight (skipped) rather than default weight `1.0`.
- **C99 FFI, WASM & CLI (`sub-rowalign-ffi`, `sub-rowalign-wasm`, `sub-rowalign-cli`)**:
  - Changed C input struct `_reserved` padding fields to `MaybeUninit<u8>` to eliminate Rust validity UB when C callers leave reserved bytes uninitialized while keeping exact `#[repr(C)]` layout.
  - Validated both odometry and observations (including finite `f32` narrowing) before mutating `WasmSeeTreeFilter` state on error.
  - Partitioned detections across all catalog rows before applying `sub-rowalign align --row ID`.
  - Rejected negative or non-finite parameters in `sub-rowalign simulate` and reported the actual capped worker count in `sub-rowalign bench`.
- **Benchmarks (`benchmarks/`)**:
  - Computed true root-mean-square error (`sqrt(mean(dx^2 + dy^2))`) for online particle-filter RMSE.
  - Added a geometry-only matched-gate `SubRowAlign` ablation row alongside full-feature results and renamed `BatchSpeedRow.speedup_vs_subrowalign` to `time_ratio_vs_subrowalign`.
- **Licensing, packaging & CI**:
  - Aligned Debian `copyright` (embedding the full DEP-5-indented `LICENSE`), `README.md`, and `sub_rowalign.h` with `MITNC-1.1` (`LicenseRef-MITNC-1.1`).
  - Normalized staged mtimes and exported `SOURCE_DATE_EPOCH` in `packaging/build-debs.sh` for reproducible `.deb` SHA-256 digests on tag rebuilds.
  - Hardened `.forgejo/workflows/release-deb.yml` to verify draft assets by SHA-256 (deleting and re-uploading stale draft assets instead of matching by size) and verify all four draft asset SHA-256s before publishing `draft: false`, followed by post-publish readback.
  - Removed silent cross-target skips in `.forgejo/workflows/ci.yml` so missing `wasm32-unknown-unknown` or `x86_64-unknown-none` targets fail CI explicitly.

## [0.1.0] - 2026-12-30

### Added
- **`sub-rowalign-core`**: `#![no_std]` + `alloc` (`#![forbid(unsafe_code)]` by default) four-stage orchard and row-crop trunk registration engine:
  - Stage 1: 1D along-track and 2D SE(2) Kabsch RANSAC with trimmed least-squares refinement.
  - Stage 2: Cascade-graph k-NN association across multi-tree gaps with optional trunk-caliper scoring.
  - Stage 3: Gap-penalized monotonic Needleman-Wunsch / DTW sequence alignment with replant caliper drop flagging (`SuspectedReplant`) and reusable `RowAlignWorkspace`.
  - Stage 4: `SeeTreeFilter` deterministic online trunk-width particle filter with headland turn tracking.
  - Opt-in `simd` feature (AVX2+FMA, SSE4.1, NEON, WASM SIMD128) and opt-in `std` feature (`align_rows_parallel()`).
- **`sub-rowalign-cli`**: `simulate`, `align`, `localize`, `verify`, and `bench --check-gates` CLI binary.
- **`sub-rowalign-ffi`**: panic-safe C99 FFI (`cdylib` + `staticlib` + `rlib`), `sub_rowalign.h`, ELF SONAME `libsub_rowalign.so.0`, and `pkg-config` metadata.
- **`sub-rowalign-wasm`**: `wasm-bindgen` JSON bindings (`align_row_json`, `WasmSeeTreeFilter`).
- **Debian packaging**: `packaging/build-debs.sh` producing `sub-rowalign`, `libsubrowalign0`, `libsubrowalign-dev`, and `SHA256SUMS`.
- **Comparative benchmark suite**: standalone `benchmarks/` harness comparing accuracy and throughput against classic baselines.
