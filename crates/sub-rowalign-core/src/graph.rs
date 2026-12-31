//! Stage 2 — Tree-SLAM cascade-graph k-NN neighborhood association (`arxiv:2507.12093`).
//!
//! Builds a k-NN spatial neighborhood graph over Stage-1-aligned detections within
//! `graph_max_edge_m` (default 4.0 m) using an `O(M * k)` sliding window along sorted
//! `along_track_m` with compact fixed-size storage (`k <= 4`) and zero per-node heap allocations.

use alloc::vec::Vec;

use crate::frame::{abs_f64, RowFrame};
use crate::math::{abs_f32, fast_sqrt_f32};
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
pub(crate) struct EdgeVec {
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
    det_s: Vec<f32>,
    det_n: Vec<f32>,
    scratch: Vec<(f32, EdgeVec)>,
}

impl NeighborhoodGraph {
    /// Heap bytes retained by this graph's reusable buffers.
    #[cfg(feature = "std")]
    pub(crate) fn retained_bytes(&self) -> usize {
        self.fixed4.capacity() * core::mem::size_of::<Node4>()
            + self.edges.capacity() * core::mem::size_of::<EdgeVec>()
            + self.offsets.capacity() * core::mem::size_of::<u32>()
            + self.det_s.capacity() * core::mem::size_of::<f32>()
            + self.det_n.capacity() * core::mem::size_of::<f32>()
            + self.scratch.capacity() * core::mem::size_of::<(f32, EdgeVec)>()
    }

    /// Constructs the k-NN spatial neighborhood graph for detections sorted by `s_m`.
    pub fn build(dets: &[AlignedDetection], cfg: &AlignConfig) -> Self {
        let mut graph = Self::default();
        graph.rebuild(dets, cfg);
        graph
    }

    /// Rebuilds the k-NN spatial neighborhood graph in place, reusing internal allocations.
    pub(crate) fn rebuild(&mut self, dets: &[AlignedDetection], cfg: &AlignConfig) {
        let m = dets.len();
        // Cap effective `k` to `min(m - 1, 64)` so huge `graph_knn` values never cause OOM.
        let k = (cfg.graph_knn as usize)
            .max(1)
            .min(m.saturating_sub(1))
            .min(64);
        let max_edge = cfg.graph_max_edge_m as f32;
        let max_edge2 = max_edge * max_edge;

        // Pack `s_m` and `n_m` into contiguous `f32` L1-hot arrays (avoids 56 B AoS strides).
        self.det_s.clear();
        self.det_n.clear();
        self.det_s.reserve(m);
        self.det_n.reserve(m);
        for d in dets {
            self.det_s.push(d.s_m as f32);
            self.det_n.push(d.n_m as f32);
        }
        let ds_arr = &self.det_s;
        let dn_arr = &self.det_n;

        if k == 0 {
            self.use_fixed4 = true;
            self.fixed4.clear();
            self.fixed4.resize(m, Node4::default());
            return;
        }

        if k <= 4 {
            self.use_fixed4 = true;
            self.fixed4.clear();
            self.fixed4.reserve(m);

            for i in 0..m {
                let si = ds_arr[i];
                let ni = dn_arr[i];

                let mut top_d2 = [f32::INFINITY; 4];
                let mut top_ev = [EdgeVec::default(); 4];
                let mut count = 0usize;
                let mut worst_idx = 0usize;
                let mut worst_d2 = max_edge2;

                // Two-pointer closest-|ds| merge: exits as soon as both sides exceed `max_edge`,
                // or (once full) cannot improve on `worst_d2`. Matches `<= max_edge2` boundary.
                let mut l = i;
                let mut r = i + 1;
                loop {
                    let ds_l = if l > 0 {
                        si - ds_arr[l - 1]
                    } else {
                        f32::INFINITY
                    };
                    let ds_r = if r < m { ds_arr[r] - si } else { f32::INFINITY };
                    let pick_left = ds_l <= ds_r;
                    let abs_ds = if pick_left { ds_l } else { ds_r };
                    let ds2 = abs_ds * abs_ds;
                    if abs_ds > max_edge || (count == k && ds2 >= worst_d2) {
                        break;
                    }
                    let (ds, dn) = if pick_left {
                        l -= 1;
                        (-ds_l, dn_arr[l] - ni)
                    } else {
                        let idx = r;
                        r += 1;
                        (ds_r, dn_arr[idx] - ni)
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

        // General path for graph_knn > 4 (capped at `min(m - 1, 64)`).
        self.use_fixed4 = false;
        self.edges.clear();
        self.edges.reserve(m.saturating_mul(k.min(8)));
        self.offsets.clear();
        self.offsets.reserve(m + 1);
        self.offsets.push(0);

        for i in 0..m {
            self.scratch.clear();
            let si = ds_arr[i];
            let ni = dn_arr[i];

            let mut l = i;
            while l > 0 {
                l -= 1;
                let ds = ds_arr[l] - si;
                if -ds > max_edge {
                    break;
                }
                let dn = dn_arr[l] - ni;
                let d2 = ds * ds + dn * dn;
                if d2 <= max_edge2 && d2 > 1e-12 {
                    self.scratch.push((d2, EdgeVec { ds, dn }));
                }
            }

            let mut r = i + 1;
            while r < m {
                let ds = ds_arr[r] - si;
                if ds > max_edge {
                    break;
                }
                let dn = dn_arr[r] - ni;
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
    pub(crate) fn det_edges(&self, det_idx: usize) -> &[EdgeVec] {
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
        let tol = cfg.graph_edge_tol_m as f32;
        let tol2 = tol * tol;
        let inv_tol = if tol > 0.0 {
            let inv = 1.0_f32 / tol;
            if inv.is_finite() {
                inv
            } else {
                0.0_f32
            }
        } else {
            0.0_f32
        };
        let inv_spacing = (1.0 / frame.median_spacing_m().max(1e-6)) as f32;
        self.topology_score_fast(
            det_idx,
            slot_idx,
            frame.slot_s_f32(),
            inv_spacing,
            tol,
            tol2,
            inv_tol,
        )
    }

    /// Hot-path `f32` branch-unified topology score using O(1) index estimation on `slot_s_f32`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(crate) fn topology_score_fast(
        &self,
        det_idx: usize,
        slot_idx: usize,
        slot_s: &[f32],
        inv_spacing: f32,
        tol: f32,
        tol2: f32,
        inv_tol: f32,
    ) -> f64 {
        let det_edges = self.det_edges(det_idx);
        if det_edges.is_empty() {
            return 0.5;
        }
        Self::topology_score_for_edges(
            det_edges,
            1.0 / (det_edges.len() as f64),
            slot_idx,
            slot_s,
            inv_spacing,
            tol,
            tol2,
            inv_tol,
        )
    }

    /// Evaluates topology score for pre-fetched `det_edges` (hoists edge slice lookup and
    /// `1.0 / det_edges.len()` outside the inner candidate-slot loop in Stage 3 DTW).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(crate) fn topology_score_for_edges(
        det_edges: &[EdgeVec],
        inv_edge_len: f64,
        slot_idx: usize,
        slot_s: &[f32],
        inv_spacing: f32,
        tol: f32,
        tol2: f32,
        inv_tol: f32,
    ) -> f64 {
        if det_edges.is_empty() {
            return 0.5;
        }

        let n = slot_s.len();
        let last = (n - 1) as isize;
        let sj = slot_s[slot_idx];
        let mut matched_weight = 0.0_f32;

        for edge in det_edges {
            let dn2 = edge.dn * edge.dn;
            if dn2 > tol2 {
                continue;
            }
            let ds = edge.ds;
            let target_s = sj + ds;

            // Branch-unified O(1) index estimate + exact bracket around `target_s`.
            let step = (ds * inv_spacing + if ds >= 0.0 { 0.5_f32 } else { -0.5_f32 }) as isize;
            let mut p = (slot_idx as isize + step).clamp(0, last) as usize;
            while p + 1 < n && slot_s[p + 1] <= target_s {
                p += 1;
            }
            while p > 0 && slot_s[p] > target_s {
                p -= 1;
            }

            // Nearest slot `!= slot_idx` is guaranteed to be `lo_i` or `hi_i`.
            let lo_i = if p == slot_idx { p.wrapping_sub(1) } else { p };
            let hi_i = if p + 1 == slot_idx { p + 2 } else { p + 1 };
            let mut best_err_s = if lo_i < n {
                abs_f32(slot_s[lo_i] - target_s)
            } else {
                f32::INFINITY
            };
            if hi_i < n {
                let e_hi = abs_f32(slot_s[hi_i] - target_s);
                if e_hi < best_err_s {
                    best_err_s = e_hi;
                }
            }

            if best_err_s > tol {
                continue;
            }
            let err2 = best_err_s * best_err_s + dn2;
            if err2 <= tol2 {
                let frac = if err2 > 0.0 && inv_tol > 0.0 {
                    (fast_sqrt_f32(err2) * inv_tol).min(1.0)
                } else {
                    0.0
                };
                matched_weight += 1.0 - 0.3 * frac;
            }
        }

        ((matched_weight as f64) * inv_edge_len).clamp(0.0, 1.0)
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
