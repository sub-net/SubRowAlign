# SubRowAlign

**SubRowAlign** is a pure-Rust library for gap-tolerant orchard and row-crop trunk registration using RANSAC, Dynamic Time Warping (DTW), and cascade-graph matching under RTK-degraded or GNSS-denied navigation.

- **Canonical repository:** <https://git.exil.es/algo/SubRowAlign>

## Overview

Autonomous field robots operating under dense tree canopies frequently suffer GNSS multipath and RTK dropouts, while repeated rows of similar trunks create severe perceptual aliasing. SubRowAlign registers observed trunk detections against prior row maps even when trunks are missing, occluded, or falsely detected:

- **RANSAC geometric hypothesis generation** to reject outliers and estimate initial row orientation and rigid transforms.
- **Gap-tolerant Dynamic Time Warping (DTW)** along row sequences to align variable trunk spacings despite missing trees, double detections, and partial scans.
- **Cascade-graph matching** to disambiguate parallel rows and enforce global neighborhood consistency across multi-row passes.
- **Deterministic pure-Rust implementation** suitable for onboard robotics localization and offline mapping pipelines.

## Target Crate Structure

- **`sub-rowalign-core`** (`sub_rowalign_core`): core registration algorithms (RANSAC alignment, gap-tolerant DTW sequence matcher, and cascade-graph global correspondence solver).
- **`sub-rowalign-cli`** (`sub-rowalign`): command-line tool for offline trunk-map alignment, correspondence diagnostics, and accuracy evaluation.
- **`sub-rowalign-ffi`** (`libsub_rowalign`): panic-safe C99 FFI (`cdylib` + `staticlib` + `rlib`) for integration with robotics middleware and C/C++ stacks.

## Status

Initial repository bootstrap. Algorithm specification and crate implementation are in progress.

## License

MIT — see [LICENSE](LICENSE).
