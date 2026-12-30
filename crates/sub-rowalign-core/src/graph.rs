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
    scratch: Vec<(f64, EdgeVec)>,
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
        let max_edge = cfg.graph_max_edge_m;
        let max_edge2 = max_edge * max_edge;

        if k <= 4 {
            self.use_fixed4 = true;
            self.fixed4.clear();
            self.fixed4.reserve(m);

            for i in 0..m {
                let si = dets[i].s_m;
                let ni = dets[i].n_m;

                let mut top_d2 = [f64::INFINITY; 4];
                let mut top_ev = [EdgeVec::default(); 4];
                let mut count = 0usize;
                let mut worst_idx = 0usize;
                let mut worst_d2 = max_edge2;

                // Helper closure inlined manually for left and right sliding windows.
                let mut l = i;
                while l > 0 {
                    l -= 1;
                    let ds = dets[l].s_m - si;
                    let ds2 = ds * ds;
                    if ds2 > worst_d2 || -ds > max_edge {
                        break;
                    }
                    let dn = dets[l].n_m - ni;
                    let d2 = ds2 + dn * dn;
                    if d2 <= max_edge2 && d2 > 1e-12 {
                        let ev = EdgeVec {
                            ds: ds as f32,
                            dn: dn as f32,
                        };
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

                let mut r = i + 1;
                while r < m {
                    let ds = dets[r].s_m - si;
                    let ds2 = ds * ds;
                    if ds2 > worst_d2 || ds > max_edge {
                        break;
                    }
                    let dn = dets[r].n_m - ni;
                    let d2 = ds2 + dn * dn;
                    if d2 <= max_edge2 && d2 > 1e-12 {
                        let ev = EdgeVec {
                            ds: ds as f32,
                            dn: dn as f32,
                        };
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
                    r += 1;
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
                let ds = dets[l].s_m - si;
                if -ds > max_edge {
                    break;
                }
                let dn = dets[l].n_m - ni;
                let d2 = ds * ds + dn * dn;
                if d2 <= max_edge2 && d2 > 1e-12 {
                    self.scratch.push((
                        d2,
                        EdgeVec {
                            ds: ds as f32,
                            dn: dn as f32,
                        },
                    ));
                }
            }

            let mut r = i + 1;
            while r < m {
                let ds = dets[r].s_m - si;
                if ds > max_edge {
                    break;
                }
                let dn = dets[r].n_m - ni;
                let d2 = ds * ds + dn * dn;
                if d2 <= max_edge2 && d2 > 1e-12 {
                    self.scratch.push((
                        d2,
                        EdgeVec {
                            ds: ds as f32,
                            dn: dn as f32,
                        },
                    ));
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
        let det_edges = self.det_edges(det_idx);
        if det_edges.is_empty() {
            return 0.5;
        }

        let slot_s = frame.slot_s();
        let n = slot_s.len();
        let sj = slot_s[slot_idx];
        let tol = cfg.graph_edge_tol_m;
        let tol2 = tol * tol;
        let inv_tol = 1.0 / tol;
        let mut matched_weight = 0.0_f64;

        for edge in det_edges {
            let dn = edge.dn as f64;
            let dn2 = dn * dn;
            if dn2 > tol2 {
                continue;
            }
            let ds = edge.ds as f64;
            let target_s = sj + ds;

            // Local directional walk from `slot_idx` (typically 1-4 L1-hot steps, zero binary search).
            let best_err_s = if ds >= 0.0 {
                let mut p = slot_idx + 1;
                if p < n {
                    while p + 1 < n && slot_s[p + 1] < target_s {
                        p += 1;
                    }
                    let mut err = abs_f64(slot_s[p] - target_s);
                    if p + 1 < n {
                        let e_next = abs_f64(slot_s[p + 1] - target_s);
                        if e_next < err {
                            err = e_next;
                        }
                    }
                    if ds == 0.0 && slot_idx > 0 {
                        let e_prev = abs_f64(slot_s[slot_idx - 1] - target_s);
                        if e_prev < err {
                            err = e_prev;
                        }
                    }
                    err
                } else if slot_idx > 0 {
                    abs_f64(slot_s[slot_idx - 1] - target_s)
                } else {
                    f64::INFINITY
                }
            } else if slot_idx > 0 {
                let mut p = slot_idx - 1;
                while p > 0 && slot_s[p - 1] > target_s {
                    p -= 1;
                }
                let mut err = abs_f64(slot_s[p] - target_s);
                if p > 0 {
                    let e_prev = abs_f64(slot_s[p - 1] - target_s);
                    if e_prev < err {
                        err = e_prev;
                    }
                }
                err
            } else if slot_idx + 1 < n {
                abs_f64(slot_s[slot_idx + 1] - target_s)
            } else {
                f64::INFINITY
            };

            let err2 = best_err_s * best_err_s + dn2;
            if err2 <= tol2 {
                matched_weight += 1.0 - 0.3 * (fast_sqrt_f32(err2 as f32) as f64 * inv_tol);
            }
        }

        (matched_weight / det_edges.len() as f64).clamp(0.0, 1.0)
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
