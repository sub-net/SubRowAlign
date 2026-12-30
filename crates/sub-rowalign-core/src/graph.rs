//! Stage 2 — Tree-SLAM cascade-graph k-NN neighborhood association (`arxiv:2507.12093`).
//!
//! Builds a k-NN spatial neighborhood graph over Stage-1-aligned detections within
//! `graph_max_edge_m` (default 4.0 m) using an `O(M * k)` sliding window along sorted
//! `along_track_m` with compact fixed-size storage (`k <= 4`) and zero per-node heap allocations.

use alloc::vec::Vec;

use crate::frame::{abs_f64, RowFrame};
use crate::math::fast_sqrt_f32;
use crate::types::{AlignConfig, PlantingSlot, TrunkDetection};

/// Stage-1-aligned detection prepared for Stage 2 and Stage 3.
#[derive(Clone, Copy, Debug)]
pub struct AlignedDetection {
    /// Original detection.
    pub det: TrunkDetection,
    /// Aligned along-track coordinate `s` (metres) after Stage 1 transform.
    pub s_m: f64,
    /// Aligned signed cross-track coordinate `n` (metres) after Stage 1 transform.
    pub n_m: f64,
}

/// Directed edge vector `(ds, dn)` from a detection to one of its k-NN neighbors.
#[derive(Clone, Copy, Debug, Default)]
struct EdgeVec {
    ds: f32,
    dn: f32,
}

/// Fixed-capacity compact node for the common `graph_knn <= 4` path (36 bytes, zero indirection).
#[derive(Clone, Copy, Debug, Default)]
struct Node4 {
    edges: [EdgeVec; 4],
    len: u8,
}

/// Precomputed k-NN spatial neighborhood graph over ordered in-corridor detections.
#[derive(Clone, Debug, Default)]
pub struct NeighborhoodGraph {
    use_fixed4: bool,
    fixed4: Vec<Node4>,
    edges: Vec<EdgeVec>,
    offsets: Vec<u32>,
    scratch: Vec<(f32, EdgeVec)>,
}

impl NeighborhoodGraph {
    /// Constructs the k-NN spatial neighborhood graph for detections sorted by `s_m`.
    pub fn build(dets: &[AlignedDetection], cfg: &AlignConfig) -> Self {
        let mut graph = Self::default();
        graph.rebuild(dets, cfg);
        graph
    }

    /// Rebuilds the k-NN spatial neighborhood graph in place, reusing internal allocations.
    pub(crate) fn rebuild(&mut self, dets: &[AlignedDetection], cfg: &AlignConfig) {
        let m = dets.len();
        let k = (cfg.graph_knn as usize).max(1);
        let max_edge = cfg.graph_max_edge_m as f32;
        let max_edge2 = max_edge * max_edge;

        if k <= 4 {
            self.use_fixed4 = true;
            self.fixed4.clear();
            self.fixed4.reserve(m);

            for i in 0..m {
                let si = dets[i].s_m;
                let ni = dets[i].n_m;

                let mut top_d2 = [f32::INFINITY; 4];
                let mut top_ev = [EdgeVec::default(); 4];
                let mut count = 0usize;
                let mut worst_idx = 0usize;
                let mut worst_d2 = max_edge2;

                // Two-pointer closest-|ds| merge: exits as soon as both sides exceed `worst_d2`.
                let mut l = i;
                let mut r = i + 1;
                loop {
                    let ds_l = if l > 0 {
                        (si - dets[l - 1].s_m) as f32
                    } else {
                        f32::INFINITY
                    };
                    let ds_r = if r < m {
                        (dets[r].s_m - si) as f32
                    } else {
                        f32::INFINITY
                    };
                    let pick_left = ds_l <= ds_r;
                    let abs_ds = if pick_left { ds_l } else { ds_r };
                    let ds2 = abs_ds * abs_ds;
                    if abs_ds > max_edge || ds2 >= worst_d2 {
                        break;
                    }
                    let (ds, dn) = if pick_left {
                        l -= 1;
                        (-ds_l, (dets[l].n_m - ni) as f32)
                    } else {
                        let idx = r;
                        r += 1;
                        (ds_r, (dets[idx].n_m - ni) as f32)
                    };
                    let d2 = ds2 + dn * dn;
                    if d2 <= max_edge2 && d2 > 1e-12 {
                        let ev = EdgeVec { ds, dn };
                        if count < k {
                            top_d2[count] = d2;
                            top_ev[count] = ev;
                            count += 1;
                            if count == k {
                                let mut wi = 0usize;
                                for t in 1..k {
                                    if top_d2[t] > top_d2[wi] {
                                        wi = t;
                                    }
                                }
                                worst_idx = wi;
                                worst_d2 = top_d2[wi];
                            }
                        } else if d2 < worst_d2 {
                            top_d2[worst_idx] = d2;
                            top_ev[worst_idx] = ev;
                            let mut wi = 0usize;
                            for t in 1..k {
                                if top_d2[t] > top_d2[wi] {
                                    wi = t;
                                }
                            }
                            worst_idx = wi;
                            worst_d2 = top_d2[wi];
                        }
                    }
                }

                self.fixed4.push(Node4 {
                    edges: top_ev,
                    len: count as u8,
                });
            }
            return;
        }

        // General path for graph_knn > 4.
        self.use_fixed4 = false;
        self.edges.clear();
        self.edges.reserve(m * k);
        self.offsets.clear();
        self.offsets.reserve(m + 1);
        self.offsets.push(0);

        for i in 0..m {
            self.scratch.clear();
            let si = dets[i].s_m;
            let ni = dets[i].n_m;

            let mut l = i;
            while l > 0 {
                l -= 1;
                let ds = (dets[l].s_m - si) as f32;
                if -ds > max_edge {
                    break;
                }
                let dn = (dets[l].n_m - ni) as f32;
                let d2 = ds * ds + dn * dn;
                if d2 <= max_edge2 && d2 > 1e-12 {
                    self.scratch.push((d2, EdgeVec { ds, dn }));
                }
            }

            let mut r = i + 1;
            while r < m {
                let ds = (dets[r].s_m - si) as f32;
                if ds > max_edge {
                    break;
                }
                let dn = (dets[r].n_m - ni) as f32;
                let d2 = ds * ds + dn * dn;
                if d2 <= max_edge2 && d2 > 1e-12 {
                    self.scratch.push((d2, EdgeVec { ds, dn }));
                }
                r += 1;
            }

            if self.scratch.len() > k {
                self.scratch
                    .select_nth_unstable_by(k, |a, b| a.0.total_cmp(&b.0));
                self.scratch.truncate(k);
            }
            for &(_, ev) in &self.scratch {
                self.edges.push(ev);
            }
            self.offsets.push(self.edges.len() as u32);
        }
    }

    #[inline(always)]
    fn det_edges(&self, det_idx: usize) -> &[EdgeVec] {
        if self.use_fixed4 {
            let node = &self.fixed4[det_idx];
            &node.edges[..node.len as usize]
        } else {
            let start = self.offsets[det_idx] as usize;
            let end = self.offsets[det_idx + 1] as usize;
            &self.edges[start..end]
        }
    }

    /// Evaluates the cascade neighborhood edge-topology consistency score in `[0.0, 1.0]`
    /// for associating detection `det_idx` with catalog slot `slot_idx`.
    #[inline]
    pub fn topology_score(
        &self,
        det_idx: usize,
        slot_idx: usize,
        frame: &RowFrame,
        cfg: &AlignConfig,
    ) -> f64 {
        let tol = cfg.graph_edge_tol_m;
        let tol2 = (tol * tol) as f32;
        let inv_tol = (1.0 / tol) as f32;
        let inv_spacing = 1.0 / frame.median_spacing_m().max(1e-6);
        self.topology_score_fast(det_idx, slot_idx, frame.slot_s(), inv_spacing, tol, tol2, inv_tol)
    }

    /// Hot-path topology score using precomputed `inv_spacing` for O(1) index estimation.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(crate) fn topology_score_fast(
        &self,
        det_idx: usize,
        slot_idx: usize,
        slot_s: &[f64],
        inv_spacing: f64,
        tol: f64,
        tol2: f32,
        inv_tol: f32,
    ) -> f64 {
        let det_edges = self.det_edges(det_idx);
        if det_edges.is_empty() {
            return 0.5;
        }

        let n = slot_s.len();
        let sj = slot_s[slot_idx];
        let mut matched_weight = 0.0_f32;

        for edge in det_edges {
            let dn2 = edge.dn * edge.dn;
            if dn2 > tol2 {
                continue;
            }
            let ds = edge.ds as f64;
            let target_s = sj + ds;

            let best_err_s = if ds > 0.0 {
                if slot_idx + 1 < n {
                    let step = ((ds * inv_spacing + 0.5) as usize).max(1);
                    let mut p = (slot_idx + step).min(n - 1);
                    if slot_s[p] > target_s {
                        while p > slot_idx + 1 && slot_s[p - 1] >= target_s {
                            p -= 1;
                        }
                        let mut err = slot_s[p] - target_s;
                        if p > slot_idx + 1 {
                            let e_prev = target_s - slot_s[p - 1];
                            if e_prev < err {
                                err = e_prev;
                            }
                        }
                        err
                    } else {
                        while p + 1 < n && slot_s[p + 1] < target_s {
                            p += 1;
                        }
                        let mut err = target_s - slot_s[p];
                        if p + 1 < n {
                            let e_next = slot_s[p + 1] - target_s;
                            if e_next < err {
                                err = e_next;
                            }
                        }
                        err
                    }
                } else if slot_idx > 0 {
                    abs_f64(slot_s[slot_idx - 1] - target_s)
                } else {
                    f64::INFINITY
                }
            } else if ds < 0.0 {
                if slot_idx > 0 {
                    let step = (((-ds) * inv_spacing + 0.5) as usize).max(1);
                    let mut p = slot_idx.saturating_sub(step);
                    if slot_s[p] < target_s {
                        while p + 1 < slot_idx && slot_s[p + 1] <= target_s {
                            p += 1;
                        }
                        let mut err = target_s - slot_s[p];
                        if p + 1 < slot_idx {
                            let e_next = slot_s[p + 1] - target_s;
                            if e_next < err {
                                err = e_next;
                            }
                        }
                        err
                    } else {
                        while p > 0 && slot_s[p - 1] > target_s {
                            p -= 1;
                        }
                        let mut err = slot_s[p] - target_s;
                        if p > 0 {
                            let e_prev = target_s - slot_s[p - 1];
                            if e_prev < err {
                                err = e_prev;
                            }
                        }
                        err
                    }
                } else if slot_idx + 1 < n {
                    abs_f64(slot_s[slot_idx + 1] - target_s)
                } else {
                    f64::INFINITY
                }
            } else {
                let e_next = if slot_idx + 1 < n {
                    abs_f64(slot_s[slot_idx + 1] - target_s)
                } else {
                    f64::INFINITY
                };
                let e_prev = if slot_idx > 0 {
                    abs_f64(slot_s[slot_idx - 1] - target_s)
                } else {
                    f64::INFINITY
                };
                if e_prev < e_next {
                    e_prev
                } else {
                    e_next
                }
            };

            if best_err_s > tol {
                continue;
            }
            let es = best_err_s as f32;
            let err2 = es * es + dn2;
            if err2 <= tol2 {
                matched_weight += 1.0 - 0.3 * (fast_sqrt_f32(err2) * inv_tol);
            }
        }

        ((matched_weight as f64) / det_edges.len() as f64).clamp(0.0, 1.0)
    }
}

/// Computes the bounded normalized caliper consistency penalty `min(|w_det - w_prior| / sigma_w, 2.0)`.
///
/// Bounded so young replants (with a large caliper drop) remain matchable to their exact slot
/// and are classified as `MatchStatus::SuspectedReplant` instead of being skipped.
#[inline]
pub fn caliper_penalty(det: &TrunkDetection, slot: &PlantingSlot, cfg: &AlignConfig) -> f64 {
    if !det.has_valid_caliper() || !slot.has_valid_caliper() || cfg.caliper_sigma_m <= 0.0 {
        return 0.0;
    }
    let diff = abs_f64(det.caliper_m as f64 - slot.prior_caliper_m as f64);
    let z = diff / cfg.caliper_sigma_m;
    if z < 2.0 {
        z
    } else {
        2.0
    }
}
