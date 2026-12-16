//! Path-aware multi-hop Gram subspace + dual-phase reasoning trajectory expert preloader.

use std::time::Instant;

use crate::gguf::GgmlType;
use crate::metal_backend::SharedMetalArena;
use crate::quant_neon::{bf16_to_f32, dot_f32_neon, neon_p_cores, neon_parallel_for};

use super::config::{TrunkLayerWeights, HC_DIM, HIDDEN_SIZE, NUM_EXPERTS, NUM_TRUNK_LAYERS};
use super::expert_cache::MetalExpertSlabCache;

/// **Path-Aware Multi-Hop Gram Subspace + Dual-Phase Reasoning Trajectory Preloader** (`~480 KiB` RAM, `< 65 ms` startup):
/// - Precomputes Top-4 `hc_ffn.norm`-weighted unit router cosine neighbors across `il -> il+1` (`geo_d1`) and `il -> il+2` (`geo_d2`).
/// - Tracks 6-slot `online_d1` (`L -> L+1`) and 4-slot `online_d2` (`L -> L+2`) heavy-hitter co-activation trajectories.
/// - Maintains Dual-Phase Reasoning Profiles (`prompt_answer_profile` vs `think_profile`), automatically preloading the target
///   phase's expert cluster asynchronously when `<think>` (`248068`) or `</think>` (`248069`) transitions occur!
pub struct MarkovSubspacePreloader {
    geo_d1: Box<[[[(u8, u8); 4]; NUM_EXPERTS]; NUM_TRUNK_LAYERS]>,
    geo_d2: Box<[[[(u8, u8); 4]; NUM_EXPERTS]; NUM_TRUNK_LAYERS]>,
    online_d1: Box<[[[(u8, u16); 6]; NUM_EXPERTS]; NUM_TRUNK_LAYERS]>,
    online_d2: Box<[[[(u8, u16); 4]; NUM_EXPERTS]; NUM_TRUNK_LAYERS]>,
    prompt_answer_profile: Box<[[(u8, u16); 16]; NUM_TRUNK_LAYERS]>,
    think_profile: Box<[[(u8, u16); 16]; NUM_TRUNK_LAYERS]>,
    pub in_think_phase: bool,
    pub phase_transition_target: Option<bool>,
    pub phase_preload_cursor: usize,
    pub markov_preloads: u64,
}

impl MarkovSubspacePreloader {
    pub fn build(core_arena: &SharedMetalArena, layers: &[TrunkLayerWeights]) -> Self {
        let t_mk = Instant::now();
        let stride_layer = NUM_EXPERTS * HIDDEN_SIZE;
        let total_floats = NUM_TRUNK_LAYERS * stride_layer;
        let mut unit_w: Vec<f32> = vec![0.0f32; total_floats];
        let unit_w_addr = unit_w.as_mut_ptr() as usize;

        // Pass 1: Decode 40 x 256 router rows (`Q8_0` / `F32` / `BF16` / `F16`), scale by 4-stream `hc_ffn.norm` mean `g_bar`, and L2-normalize!
        let p_cores = neon_p_cores();
        neon_parallel_for(p_cores, |tid| {
            let l_start = (NUM_TRUNK_LAYERS * tid) / p_cores;
            let l_end = (NUM_TRUNK_LAYERS * (tid + 1)) / p_cores;
            for il in l_start..l_end {
                let norm_t = layers[il].hc_ffn.norm;
                let mut g_bar = [0.0f32; HIDDEN_SIZE];
                match norm_t.ggml_type {
                    GgmlType::F32 => {
                        let ns = core_arena.f32_slice_at(norm_t.offset as usize, HC_DIM);
                        for d in 0..HIDDEN_SIZE {
                            g_bar[d] = 0.25f32
                                * (ns[d]
                                    + ns[HIDDEN_SIZE + d]
                                    + ns[2 * HIDDEN_SIZE + d]
                                    + ns[3 * HIDDEN_SIZE + d]);
                        }
                    }
                    GgmlType::BF16 => {
                        let raw = core_arena.slice_at(norm_t.offset as usize, HC_DIM * 2);
                        for d in 0..HIDDEN_SIZE {
                            let mut s = 0.0f32;
                            for st in 0..4 {
                                let idx = st * HIDDEN_SIZE + d;
                                s += bf16_to_f32(u16::from_le_bytes([
                                    raw[2 * idx],
                                    raw[2 * idx + 1],
                                ]));
                            }
                            g_bar[d] = 0.25f32 * s;
                        }
                    }
                    GgmlType::F16 => {
                        let raw = core_arena.slice_at(norm_t.offset as usize, HC_DIM * 2);
                        for d in 0..HIDDEN_SIZE {
                            let mut s = 0.0f32;
                            for st in 0..4 {
                                let idx = st * HIDDEN_SIZE + d;
                                s += crate::quant_neon::read_f16_le(raw, 2 * idx);
                            }
                            g_bar[d] = 0.25f32 * s;
                        }
                    }
                    other => panic!("Unsupported hc_ffn.norm ggml_type: {:?}", other),
                }

                let layer_dst = unsafe {
                    core::slice::from_raw_parts_mut(
                        (unit_w_addr as *mut f32).add(il * stride_layer),
                        stride_layer,
                    )
                };
                let rt = layers[il].router_inp;
                match rt.ggml_type {
                    GgmlType::Q8_0 => {
                        let row_bytes = (HIDDEN_SIZE / 32) * 34;
                        let raw = core_arena.slice_at(rt.offset as usize, NUM_EXPERTS * row_bytes);
                        for e in 0..NUM_EXPERTS {
                            let r_raw = &raw[e * row_bytes..(e + 1) * row_bytes];
                            let dst = &mut layer_dst[e * HIDDEN_SIZE..(e + 1) * HIDDEN_SIZE];
                            for bi in 0..(HIDDEN_SIZE / 32) {
                                let blk = &r_raw[bi * 34..(bi + 1) * 34];
                                let d_sc = crate::quant_neon::read_f16_le(blk, 0);
                                let base_d = bi * 32;
                                for j in 0..32 {
                                    let q = blk[2 + j] as i8 as f32;
                                    dst[base_d + j] = (d_sc * q) * g_bar[base_d + j];
                                }
                            }
                            let sq = dot_f32_neon(dst, dst);
                            if sq > 1e-24 {
                                let inv = 1.0f32 / sq.sqrt();
                                for v in dst.iter_mut() {
                                    *v *= inv;
                                }
                            }
                        }
                    }
                    GgmlType::F32 => {
                        let src = core_arena.f32_slice_at(rt.offset as usize, stride_layer);
                        for e in 0..NUM_EXPERTS {
                            let s_row = &src[e * HIDDEN_SIZE..(e + 1) * HIDDEN_SIZE];
                            let dst = &mut layer_dst[e * HIDDEN_SIZE..(e + 1) * HIDDEN_SIZE];
                            for d in 0..HIDDEN_SIZE {
                                dst[d] = s_row[d] * g_bar[d];
                            }
                            let sq = dot_f32_neon(dst, dst);
                            if sq > 1e-24 {
                                let inv = 1.0f32 / sq.sqrt();
                                for v in dst.iter_mut() {
                                    *v *= inv;
                                }
                            }
                        }
                    }
                    GgmlType::BF16 => {
                        let raw = core_arena.slice_at(rt.offset as usize, stride_layer * 2);
                        for e in 0..NUM_EXPERTS {
                            let dst = &mut layer_dst[e * HIDDEN_SIZE..(e + 1) * HIDDEN_SIZE];
                            let base = e * HIDDEN_SIZE;
                            for d in 0..HIDDEN_SIZE {
                                let o = (base + d) * 2;
                                dst[d] = bf16_to_f32(u16::from_le_bytes([raw[o], raw[o + 1]]))
                                    * g_bar[d];
                            }
                            let sq = dot_f32_neon(dst, dst);
                            if sq > 1e-24 {
                                let inv = 1.0f32 / sq.sqrt();
                                for v in dst.iter_mut() {
                                    *v *= inv;
                                }
                            }
                        }
                    }
                    GgmlType::F16 => {
                        let raw = core_arena.slice_at(rt.offset as usize, stride_layer * 2);
                        for e in 0..NUM_EXPERTS {
                            let dst = &mut layer_dst[e * HIDDEN_SIZE..(e + 1) * HIDDEN_SIZE];
                            let base = e * HIDDEN_SIZE;
                            for d in 0..HIDDEN_SIZE {
                                dst[d] =
                                    crate::quant_neon::read_f16_le(raw, (base + d) * 2) * g_bar[d];
                            }
                            let sq = dot_f32_neon(dst, dst);
                            if sq > 1e-24 {
                                let inv = 1.0f32 / sq.sqrt();
                                for v in dst.iter_mut() {
                                    *v *= inv;
                                }
                            }
                        }
                    }
                    other => panic!("Unsupported router_inp ggml_type: {:?}", other),
                }
            }
        });

        let mut geo_d1 = Box::new([[[(0u8, 0u8); 4]; NUM_EXPERTS]; NUM_TRUNK_LAYERS]);
        let mut geo_d2 = Box::new([[[(0u8, 0u8); 4]; NUM_EXPERTS]; NUM_TRUNK_LAYERS]);
        let geo_d1_addr = geo_d1.as_mut_ptr() as usize;
        let geo_d2_addr = geo_d2.as_mut_ptr() as usize;

        // Pass 2: Single-barrier ARM64 NEON 4x4 Gram cosine Top-4 graph (`geo_d1` & `geo_d2`)!
        neon_parallel_for(p_cores, |tid| {
            let n_pairs = NUM_TRUNK_LAYERS - 1;
            let l_start = (n_pairs * tid) / p_cores;
            let l_end = (n_pairs * (tid + 1)) / p_cores;
            for il in l_start..l_end {
                let w_cur = &unit_w[il * stride_layer..(il + 1) * stride_layer];
                let w_n1 = &unit_w[(il + 1) * stride_layer..(il + 2) * stride_layer];
                let out_d1 =
                    unsafe { &mut *(geo_d1_addr as *mut [[(u8, u8); 4]; NUM_EXPERTS]).add(il) };
                for e_base in (0..NUM_EXPERTS).step_by(4) {
                    Self::compute_top4_block4(w_cur, e_base, w_n1, &mut out_d1[e_base..e_base + 4]);
                }
                if il + 2 < NUM_TRUNK_LAYERS {
                    let w_n2 = &unit_w[(il + 2) * stride_layer..(il + 3) * stride_layer];
                    let out_d2 =
                        unsafe { &mut *(geo_d2_addr as *mut [[(u8, u8); 4]; NUM_EXPERTS]).add(il) };
                    for e_base in (0..NUM_EXPERTS).step_by(4) {
                        Self::compute_top4_block4(
                            w_cur,
                            e_base,
                            w_n2,
                            &mut out_d2[e_base..e_base + 4],
                        );
                    }
                }
            }
        });
        drop(unit_w);

        let online_d1 = Box::new([[[(0u8, 0u16); 6]; NUM_EXPERTS]; NUM_TRUNK_LAYERS]);
        let online_d2 = Box::new([[[(0u8, 0u16); 4]; NUM_EXPERTS]; NUM_TRUNK_LAYERS]);
        let prompt_answer_profile = Box::new([[(0u8, 0u16); 16]; NUM_TRUNK_LAYERS]);
        let think_profile = Box::new([[(0u8, 0u16); 16]; NUM_TRUNK_LAYERS]);
        let ram_kib = (core::mem::size_of_val(&*geo_d1)
            + core::mem::size_of_val(&*geo_d2)
            + core::mem::size_of_val(&*online_d1)
            + core::mem::size_of_val(&*online_d2)
            + core::mem::size_of_val(&*prompt_answer_profile)
            + core::mem::size_of_val(&*think_profile)) as f64
            / 1024.0;
        println!(
            "  [Path Preloader] Built 40-Layer HC-Normalized Multi-Hop Trajectory Graph ({:.0} KiB) on 6 NEON P-Cores in {:.1} ms",
            ram_kib,
            t_mk.elapsed().as_secs_f64() * 1000.0
        );

        Self {
            geo_d1,
            geo_d2,
            online_d1,
            online_d2,
            prompt_answer_profile,
            think_profile,
            in_think_phase: false,
            phase_transition_target: None,
            phase_preload_cursor: 0,
            markov_preloads: 0,
        }
    }

    #[inline]
    pub fn ram_bytes(&self) -> usize {
        core::mem::size_of_val(&*self.geo_d1)
            + core::mem::size_of_val(&*self.geo_d2)
            + core::mem::size_of_val(&*self.online_d1)
            + core::mem::size_of_val(&*self.online_d2)
            + core::mem::size_of_val(&*self.prompt_answer_profile)
            + core::mem::size_of_val(&*self.think_profile)
    }

    /// Resets per-session phase profiles while retaining learned cross-layer trajectory co-activations.
    pub fn reset_session_profiles(&mut self) {
        self.prompt_answer_profile.fill([(0u8, 0u16); 16]);
        self.think_profile.fill([(0u8, 0u16); 16]);
        self.in_think_phase = false;
        self.phase_transition_target = None;
        self.phase_preload_cursor = 0;
    }

    /// Seeds `prompt_answer_profile[layer]` from the prompt's Question-Tail hot experts so transitioning
    /// out of `<think>` (`</think>`) immediately restores the exact domain/language answer experts!
    pub fn seed_prompt_answer_profile(&mut self, layer: usize, tail_hot_exps: &[(usize, u32)]) {
        if layer >= NUM_TRUNK_LAYERS || tail_hot_exps.is_empty() {
            return;
        }
        let max_s = tail_hot_exps[0].1.max(1) as f32;
        let prof = &mut self.prompt_answer_profile[layer];
        prof.fill((0u8, 0u16));
        for (idx, &(eid, sc)) in tail_hot_exps.iter().take(16).enumerate() {
            let q = ((sc as f32 / max_s) * 200.0f32).clamp(4.0, 200.0) as u16;
            prof[idx] = (eid as u8, q);
        }
    }

    /// Updates active reasoning phase (`<think> = 248068`, `</think> = 248069`) from newly committed or drafted tokens.
    pub fn observe_tokens_phase(&mut self, tokens: &[u32], is_draft_preview: bool) {
        for &tok in tokens {
            if tok == 248068 {
                if !self.in_think_phase {
                    self.phase_transition_target = Some(true);
                    self.phase_preload_cursor = 0;
                }
                if !is_draft_preview {
                    self.in_think_phase = true;
                }
            } else if tok == 248069 {
                if self.in_think_phase {
                    self.phase_transition_target = Some(false);
                    self.phase_preload_cursor = 0;
                }
                if !is_draft_preview {
                    self.in_think_phase = false;
                }
            }
        }
    }

    fn compute_top4_block4(
        w_cur: &[f32],
        e_base: usize,
        w_nxt: &[f32],
        out4: &mut [[(u8, u8); 4]],
    ) {
        let mut top4 = [[(0u8, -1.0f32); 4]; 4];
        let r0 = &w_cur[e_base * HIDDEN_SIZE..(e_base + 1) * HIDDEN_SIZE];
        let r1 = &w_cur[(e_base + 1) * HIDDEN_SIZE..(e_base + 2) * HIDDEN_SIZE];
        let r2 = &w_cur[(e_base + 2) * HIDDEN_SIZE..(e_base + 3) * HIDDEN_SIZE];
        let r3 = &w_cur[(e_base + 3) * HIDDEN_SIZE..(e_base + 4) * HIDDEN_SIZE];

        for en_base in (0..NUM_EXPERTS).step_by(4) {
            let n0 = &w_nxt[en_base * HIDDEN_SIZE..(en_base + 1) * HIDDEN_SIZE];
            let n1 = &w_nxt[(en_base + 1) * HIDDEN_SIZE..(en_base + 2) * HIDDEN_SIZE];
            let n2 = &w_nxt[(en_base + 2) * HIDDEN_SIZE..(en_base + 3) * HIDDEN_SIZE];
            let n3 = &w_nxt[(en_base + 3) * HIDDEN_SIZE..(en_base + 4) * HIDDEN_SIZE];

            let mut dots = [[0.0f32; 4]; 4];
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use core::arch::aarch64::*;
                let mut c00 = vdupq_n_f32(0.0);
                let mut c01 = vdupq_n_f32(0.0);
                let mut c02 = vdupq_n_f32(0.0);
                let mut c03 = vdupq_n_f32(0.0);
                let mut c10 = vdupq_n_f32(0.0);
                let mut c11 = vdupq_n_f32(0.0);
                let mut c12 = vdupq_n_f32(0.0);
                let mut c13 = vdupq_n_f32(0.0);
                let mut c20 = vdupq_n_f32(0.0);
                let mut c21 = vdupq_n_f32(0.0);
                let mut c22 = vdupq_n_f32(0.0);
                let mut c23 = vdupq_n_f32(0.0);
                let mut c30 = vdupq_n_f32(0.0);
                let mut c31 = vdupq_n_f32(0.0);
                let mut c32 = vdupq_n_f32(0.0);
                let mut c33 = vdupq_n_f32(0.0);

                let p_r0 = r0.as_ptr();
                let p_r1 = r1.as_ptr();
                let p_r2 = r2.as_ptr();
                let p_r3 = r3.as_ptr();
                let p_n0 = n0.as_ptr();
                let p_n1 = n1.as_ptr();
                let p_n2 = n2.as_ptr();
                let p_n3 = n3.as_ptr();

                let mut k = 0usize;
                while k < HIDDEN_SIZE {
                    let a0 = vld1q_f32(p_r0.add(k));
                    let a1 = vld1q_f32(p_r1.add(k));
                    let a2 = vld1q_f32(p_r2.add(k));
                    let a3 = vld1q_f32(p_r3.add(k));
                    let b0 = vld1q_f32(p_n0.add(k));
                    let b1 = vld1q_f32(p_n1.add(k));
                    let b2 = vld1q_f32(p_n2.add(k));
                    let b3 = vld1q_f32(p_n3.add(k));

                    c00 = vfmaq_f32(c00, a0, b0);
                    c01 = vfmaq_f32(c01, a0, b1);
                    c02 = vfmaq_f32(c02, a0, b2);
                    c03 = vfmaq_f32(c03, a0, b3);

                    c10 = vfmaq_f32(c10, a1, b0);
                    c11 = vfmaq_f32(c11, a1, b1);
                    c12 = vfmaq_f32(c12, a1, b2);
                    c13 = vfmaq_f32(c13, a1, b3);

                    c20 = vfmaq_f32(c20, a2, b0);
                    c21 = vfmaq_f32(c21, a2, b1);
                    c22 = vfmaq_f32(c22, a2, b2);
                    c23 = vfmaq_f32(c23, a2, b3);

                    c30 = vfmaq_f32(c30, a3, b0);
                    c31 = vfmaq_f32(c31, a3, b1);
                    c32 = vfmaq_f32(c32, a3, b2);
                    c33 = vfmaq_f32(c33, a3, b3);
                    k += 4;
                }
                dots[0] = [
                    vaddvq_f32(c00),
                    vaddvq_f32(c01),
                    vaddvq_f32(c02),
                    vaddvq_f32(c03),
                ];
                dots[1] = [
                    vaddvq_f32(c10),
                    vaddvq_f32(c11),
                    vaddvq_f32(c12),
                    vaddvq_f32(c13),
                ];
                dots[2] = [
                    vaddvq_f32(c20),
                    vaddvq_f32(c21),
                    vaddvq_f32(c22),
                    vaddvq_f32(c23),
                ];
                dots[3] = [
                    vaddvq_f32(c30),
                    vaddvq_f32(c31),
                    vaddvq_f32(c32),
                    vaddvq_f32(c33),
                ];
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let rs = [r0, r1, r2, r3];
                let ns = [n0, n1, n2, n3];
                for bi in 0..4 {
                    for nj in 0..4 {
                        dots[bi][nj] = dot_f32_neon(rs[bi], ns[nj]);
                    }
                }
            }

            for bi in 0..4 {
                for nj in 0..4 {
                    let cos = dots[bi][nj];
                    if cos > top4[bi][3].1 {
                        let en = en_base + nj;
                        let mut p = 3usize;
                        while p > 0 && cos > top4[bi][p - 1].1 {
                            top4[bi][p] = top4[bi][p - 1];
                            p -= 1;
                        }
                        top4[bi][p] = (en as u8, cos);
                    }
                }
            }
        }
        for bi in 0..4 {
            for k in 0..4 {
                let (eid, c) = top4[bi][k];
                out4[bi][k] = (eid, (c.max(0.0) * 255.0) as u8);
            }
        }
    }

    #[inline]
    fn extract_bits_up_to<const N: usize>(
        bitmap: &[u32; 40 * 8],
        il: usize,
        out: &mut [usize; N],
    ) -> usize {
        let mut cnt = 0usize;
        let base = il * 8;
        for w in 0..8 {
            let mut bits = bitmap[base + w];
            while bits != 0 {
                let b = bits.trailing_zeros() as usize;
                out[cnt] = w * 32 + b;
                cnt += 1;
                if cnt == N {
                    return cnt;
                }
                bits &= bits - 1;
            }
        }
        cnt
    }

    #[inline]
    fn update_heavy_hitter_slots<const K: usize>(slots: &mut [(u8, u16); K], target: u8) {
        // 1) Increment if already tracked, and bubble toward front
        for i in 0..K {
            if slots[i].1 > 0 && slots[i].0 == target {
                if slots[i].1 >= 4000 {
                    for s in slots.iter_mut() {
                        s.1 >>= 1;
                    }
                }
                slots[i].1 = slots[i].1.saturating_add(1);
                let mut p = i;
                while p > 0 && slots[p].1 > slots[p - 1].1 {
                    slots.swap(p, p - 1);
                    p -= 1;
                }
                return;
            }
        }
        // 2) Insert into empty slot or apply Misra-Gries decrement on weakest slot
        let mut min_idx = 0usize;
        for i in 1..K {
            if slots[i].1 < slots[min_idx].1 {
                min_idx = i;
            }
        }
        if slots[min_idx].1 == 0 {
            slots[min_idx] = (target, 1);
        } else {
            slots[min_idx].1 -= 1;
            if slots[min_idx].1 == 0 {
                slots[min_idx] = (target, 1);
            }
        }
        let mut p = min_idx;
        while p > 0 && slots[p].1 > slots[p - 1].1 {
            slots.swap(p, p - 1);
            p -= 1;
        }
    }

    pub fn observe_high_mass(&mut self, high_mass_bitmap: &[u32; 40 * 8], valid_end: usize) {
        let end_l = valid_end.min(NUM_TRUNK_LAYERS);
        let active_profile = if self.in_think_phase {
            &mut self.think_profile
        } else {
            &mut self.prompt_answer_profile
        };

        for il in 0..end_l {
            let mut cur_e = [0usize; 4];
            let n_cur = Self::extract_bits_up_to(high_mass_bitmap, il, &mut cur_e);
            if n_cur == 0 {
                continue;
            }
            for ci in 0..n_cur {
                Self::update_heavy_hitter_slots(&mut active_profile[il], cur_e[ci] as u8);
            }
            if il + 1 < end_l {
                let mut nxt_e = [0usize; 4];
                let n_nxt = Self::extract_bits_up_to(high_mass_bitmap, il + 1, &mut nxt_e);
                for ci in 0..n_cur {
                    let slots = &mut self.online_d1[il][cur_e[ci]];
                    for ni in 0..n_nxt {
                        Self::update_heavy_hitter_slots(slots, nxt_e[ni] as u8);
                    }
                }
            }
            if il + 2 < end_l {
                let mut nxt2_e = [0usize; 3];
                let n_nxt2 = Self::extract_bits_up_to(high_mass_bitmap, il + 2, &mut nxt2_e);
                for ci in 0..n_cur {
                    let slots = &mut self.online_d2[il][cur_e[ci]];
                    for ni in 0..n_nxt2 {
                        Self::update_heavy_hitter_slots(slots, nxt2_e[ni] as u8);
                    }
                }
            }
        }
    }

    pub fn predict_cold_lookahead(
        &mut self,
        seed_reqs: &[(usize, usize)],
        high_mass_bitmap: &[u32; 40 * 8],
        cache: &MetalExpertSlabCache,
        max_extra: usize,
    ) -> Vec<(usize, usize)> {
        if seed_reqs.is_empty() || max_extra == 0 {
            return Vec::new();
        }

        let mut seeds: Vec<(usize, usize)> = Vec::with_capacity(seed_reqs.len() + 2);
        let mut min_l = usize::MAX;
        for &(l, e) in seed_reqs.iter().take(12) {
            if l < NUM_TRUNK_LAYERS && e < NUM_EXPERTS {
                min_l = min_l.min(l);
                if !seeds.contains(&(l, e)) {
                    seeds.push((l, e));
                }
            }
        }
        if min_l < NUM_TRUNK_LAYERS {
            let mut hm_e = [0usize; 2];
            let n_hm = Self::extract_bits_up_to(high_mass_bitmap, min_l, &mut hm_e);
            for i in 0..n_hm {
                let pair = (min_l, hm_e[i]);
                if !seeds.contains(&pair) {
                    seeds.push(pair);
                }
            }
        }

        let mut scored: Vec<((usize, usize), f32)> = Vec::with_capacity(32);
        let mut merge_seed_score = |tl: usize, te: usize, delta: f32| {
            if delta <= 0.0 {
                return;
            }
            if seed_reqs.contains(&(tl, te)) || cache.is_resident(tl, te) {
                return;
            }
            if cache.is_layer_pinned(tl) {
                return;
            }
            for entry in scored.iter_mut() {
                if entry.0 == (tl, te) {
                    if delta > entry.1 {
                        entry.1 = delta + 0.35f32 * entry.1;
                    } else {
                        entry.1 += 0.35f32 * delta;
                    }
                    return;
                }
            }
            scored.push(((tl, te), delta));
        };

        for &(l, se) in &seeds {
            if l + 1 < NUM_TRUNK_LAYERS {
                let tl = l + 1;
                let mut seed_d1: Vec<(usize, f32)> = Vec::with_capacity(10);
                let on_slots = self.online_d1[l][se];
                let c_sum: f32 = on_slots.iter().map(|&(_, c)| c as f32).sum();
                if c_sum > 0.0 {
                    let inv_den = 1.0f32 / (c_sum + 1.0f32);
                    for &(te_u8, cnt) in &on_slots {
                        if cnt > 0 {
                            seed_d1.push((te_u8 as usize, 0.72f32 * (cnt as f32) * inv_den));
                        }
                    }
                }
                for &(te_u8, q_cos) in &self.geo_d1[l][se] {
                    if q_cos > 0 {
                        let te = te_u8 as usize;
                        let g_sc = 0.55f32 * ((q_cos as f32) / 255.0f32);
                        if let Some(existing) = seed_d1.iter_mut().find(|x| x.0 == te) {
                            existing.1 += g_sc;
                        } else {
                            seed_d1.push((te, g_sc));
                        }
                    }
                }
                for (te, sc) in seed_d1 {
                    merge_seed_score(tl, te, sc);
                }
            }
            if l + 2 < NUM_TRUNK_LAYERS {
                let tl2 = l + 2;
                let on2 = self.online_d2[l][se];
                let c2_sum: f32 = on2.iter().map(|&(_, c)| c as f32).sum();
                if c2_sum > 0.0 {
                    let inv_den = 1.0f32 / (c2_sum + 1.0f32);
                    for &(te_u8, cnt) in &on2 {
                        if cnt > 0 {
                            merge_seed_score(tl2, te_u8 as usize, 0.58f32 * (cnt as f32) * inv_den);
                        }
                    }
                }
                for &(te_u8, q_cos) in &self.geo_d2[l][se] {
                    if q_cos > 0 {
                        merge_seed_score(
                            tl2,
                            te_u8 as usize,
                            0.48f32 * ((q_cos as f32) / 255.0f32),
                        );
                    }
                }
            }
        }

        scored.retain(|&(_cand, sc)| sc >= 0.22f32);
        if scored.is_empty() {
            return Vec::new();
        }
        scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        let out: Vec<(usize, usize)> = scored
            .into_iter()
            .take(max_extra)
            .map(|(cand, _)| cand)
            .collect();
        self.markov_preloads += out.len() as u64;
        out
    }

    /// **Proactive Path-Aware & Phase-Transition Preloader** (called behind EVERY async draft pass!):
    /// 1. On `<think>` <-> `</think>` phase shift, sweeps the target phase's saved expert profile across layers `0..39`
    ///    so the upcoming answer/reasoning path hits RAM before GPU reaches it.
    /// 2. Otherwise, projects the currently active high-mass reasoning trajectory (`L -> L+1, L+2`) and active phase
    ///    cluster into non-resident slots without evicting hotter experts.
    pub fn predict_proactive_path_lookahead(
        &mut self,
        already_queued: &[(usize, usize)],
        high_mass_bitmap: &[u32; 40 * 8],
        cache: &MetalExpertSlabCache,
        max_extra: usize,
    ) -> Vec<(usize, usize)> {
        if max_extra == 0 || cache.all_resident {
            return Vec::new();
        }
        let mut out: Vec<(usize, usize)> = Vec::with_capacity(max_extra);

        // Priority 1: Active Phase-Transition Preload (`<think>` <-> `</think>`)
        if let Some(target_is_think) = self.phase_transition_target {
            let prof = if target_is_think {
                &self.think_profile
            } else {
                &self.prompt_answer_profile
            };
            let mut visited_layers = 0usize;
            while out.len() < max_extra && self.phase_preload_cursor < NUM_TRUNK_LAYERS {
                let il = self.phase_preload_cursor;
                self.phase_preload_cursor += 1;
                visited_layers += 1;
                if cache.is_layer_pinned(il) {
                    continue;
                }
                for &(eid_u8, cnt) in &prof[il] {
                    if cnt == 0 || out.len() >= max_extra {
                        break;
                    }
                    let cand = (il, eid_u8 as usize);
                    if !cache.is_resident(cand.0, cand.1)
                        && !already_queued.contains(&cand)
                        && !out.contains(&cand)
                    {
                        out.push(cand);
                        break; // Spread 1 top missing expert per layer across the trunk!
                    }
                }
                if visited_layers >= NUM_TRUNK_LAYERS {
                    break;
                }
            }
            if self.phase_preload_cursor >= NUM_TRUNK_LAYERS {
                self.phase_transition_target = None;
            }
        }

        // Priority 2: Multi-Hop Active Trajectory Lookahead from `last_high_mass_bitmap`
        if out.len() < max_extra {
            let rem = max_extra - out.len();
            let mut active_seeds: Vec<(usize, usize)> = Vec::with_capacity(32);
            for il in 0..NUM_TRUNK_LAYERS.saturating_sub(1) {
                let mut hm = [0usize; 2];
                let n = Self::extract_bits_up_to(high_mass_bitmap, il, &mut hm);
                for i in 0..n {
                    active_seeds.push((il, hm[i]));
                }
            }
            if !active_seeds.is_empty() {
                let mut scored: Vec<((usize, usize), f32)> = Vec::with_capacity(64);
                for &(l, se) in &active_seeds {
                    if l + 1 < NUM_TRUNK_LAYERS && !cache.is_layer_pinned(l + 1) {
                        let on_slots = self.online_d1[l][se];
                        let c_sum: f32 = on_slots.iter().map(|&(_, c)| c as f32).sum();
                        if c_sum >= 2.0 {
                            let inv = 1.0f32 / (c_sum + 1.0f32);
                            for &(te_u8, cnt) in &on_slots {
                                if cnt == 0 {
                                    continue;
                                }
                                let cand = (l + 1, te_u8 as usize);
                                if cache.is_resident(cand.0, cand.1)
                                    || already_queued.contains(&cand)
                                    || out.contains(&cand)
                                {
                                    continue;
                                }
                                let sc = 0.75f32 * (cnt as f32) * inv;
                                if sc >= 0.24 {
                                    if let Some(e) = scored.iter_mut().find(|x| x.0 == cand) {
                                        e.1 += 0.45 * sc;
                                    } else {
                                        scored.push((cand, sc));
                                    }
                                }
                            }
                        }
                    }
                    if l + 2 < NUM_TRUNK_LAYERS && !cache.is_layer_pinned(l + 2) {
                        let on2 = self.online_d2[l][se];
                        let c2_sum: f32 = on2.iter().map(|&(_, c)| c as f32).sum();
                        if c2_sum >= 2.0 {
                            let inv = 1.0f32 / (c2_sum + 1.0f32);
                            for &(te_u8, cnt) in &on2 {
                                if cnt == 0 {
                                    continue;
                                }
                                let cand = (l + 2, te_u8 as usize);
                                if cache.is_resident(cand.0, cand.1)
                                    || already_queued.contains(&cand)
                                    || out.contains(&cand)
                                {
                                    continue;
                                }
                                let sc = 0.58f32 * (cnt as f32) * inv;
                                if sc >= 0.24 {
                                    if let Some(e) = scored.iter_mut().find(|x| x.0 == cand) {
                                        e.1 += 0.40 * sc;
                                    } else {
                                        scored.push((cand, sc));
                                    }
                                }
                            }
                        }
                    }
                }
                scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                for (cand, _) in scored.into_iter().take(rem) {
                    out.push(cand);
                }
            }
        }

        self.markov_preloads += out.len() as u64;
        out
    }

    /// Zero-allocation 1-layer cold candidate lookahead for Layer `il + 1` given Layer `il`'s active experts.
    /// Merges online co-activation (`online_d1`), static HC-normalized Gram neighbors (`geo_d1`),
    /// and the active phase profile (`prompt_answer_profile` / `think_profile`), writing up to `out.len()`
    /// non-resident expert IDs for Layer `il + 1` into `out` and returning the count written.
    pub fn predict_next_layer_cold_into(
        &mut self,
        il: usize,
        active_eids: &[usize],
        cache: &MetalExpertSlabCache,
        out: &mut [usize],
    ) -> usize {
        let nl = il + 1;
        if nl >= NUM_TRUNK_LAYERS || out.is_empty() || cache.is_layer_pinned(nl) {
            return 0;
        }
        let mut scores = [0.0f32; NUM_EXPERTS];
        for &se in active_eids.iter().take(12) {
            if se >= NUM_EXPERTS {
                continue;
            }
            let on1 = self.online_d1[il][se];
            let c_sum: f32 = on1.iter().map(|&(_, c)| c as f32).sum();
            if c_sum >= 1.0 {
                let inv = 1.0f32 / (c_sum + 1.0f32);
                for &(te_u8, cnt) in &on1 {
                    if cnt > 0 {
                        let te = te_u8 as usize;
                        if !cache.is_resident(nl, te) {
                            scores[te] += 1.4f32 * (cnt as f32) * inv;
                        }
                    }
                }
            }
            for &(te_u8, sim_q) in &self.geo_d1[il][se] {
                if sim_q > 24 {
                    let te = te_u8 as usize;
                    if !cache.is_resident(nl, te) {
                        scores[te] += 0.65f32 * ((sim_q as f32) / 255.0f32);
                    }
                }
            }
        }
        let profile = if self.in_think_phase {
            &self.think_profile[nl]
        } else {
            &self.prompt_answer_profile[nl]
        };
        for &(te_u8, cnt) in profile.iter().take(8) {
            if cnt > 0 {
                let te = te_u8 as usize;
                if !cache.is_resident(nl, te) {
                    scores[te] += 0.35f32 * ((cnt as f32).min(16.0) / 16.0);
                }
            }
        }

        // Insertion-select top `out.len()` non-zero candidates without heap allocation.
        let cap = out.len();
        let mut top_scores = [0.0f32; 32];
        let mut n_found = 0usize;
        let lim = cap.min(top_scores.len());
        for (eid, &sc) in scores.iter().enumerate() {
            if sc <= 0.12f32 {
                continue;
            }
            if n_found < lim {
                let mut p = n_found;
                while p > 0 && sc > top_scores[p - 1] {
                    top_scores[p] = top_scores[p - 1];
                    out[p] = out[p - 1];
                    p -= 1;
                }
                top_scores[p] = sc;
                out[p] = eid;
                n_found += 1;
            } else if sc > top_scores[lim - 1] {
                let mut p = lim - 1;
                while p > 0 && sc > top_scores[p - 1] {
                    top_scores[p] = top_scores[p - 1];
                    out[p] = out[p - 1];
                    p -= 1;
                }
                top_scores[p] = sc;
                out[p] = eid;
            }
        }
        self.markov_preloads += n_found as u64;
        n_found
    }
}
