# Changelog

All notable changes to SubRowAlign are documented in this file.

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
