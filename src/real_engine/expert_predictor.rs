//! Learned Multi-Layer Expert Trajectory Predictor (`.q4pred`, `Q8_0`, `~16.9 MiB` RAM for `list 5`).
//!
//! Predicts a **5-layer future horizon (`list 5`: `d = 1..=5`, i.e., `l+1 .. l+5`)** of Top-8 expert
//! activations directly from `Qwen4-35B-A3B`'s own pre-MoE normalized hidden state `h_l ∈ R^2048`
//! (`cur_2048`) via a per-layer Shared-Bottleneck Low-Rank MLP (`2048 -> R -> 256×H`, `SiLU`, default
//! `R = 128`, `H = 5`):
//! - **Zero external dependencies**: trained self-supervised on Apple AMX (`Accelerate` `cblas_sgemm`).
//! - **Zero heap allocations in decode hot path**: evaluates the shared bottleneck ONCE per token and
//!   all `H <= 5` horizon heads via NEON `Q8_0` GEMV (`< 0.08 ms/layer`) overlapped with Metal GPU.
//! - **5-Hop Rolling Trajectory Ensemble**: folds predictions from `L-5 .. L-1` into calibrated batch
//!   inclusion probabilities `P(expert e needed by >= 1 token in batch) ∈ [0, 1]` for both `d = 1`
//!   (`Zone 2`) and high-confidence `d = 2..5` (`Zone 1` SLRU `Probationary`) horizon prefetching!

pub mod trace;
pub mod trainer;

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::gguf::GgmlType;
use crate::quant_neon::{
    gemv_quant_neon, neon_parallel_for, quantize_row_f32_to_q8_0, quantize_row_q8, ActQ8Block,
};

use super::config::{HIDDEN_SIZE, MAX_BATCH, NUM_EXPERTS, NUM_TRUNK_LAYERS};

pub const Q4PRED_MAGIC_V1: &[u8; 8] = b"Q4PR0001";
pub const Q4PRED_MAGIC_V2: &[u8; 8] = b"Q4PR0002";
pub const Q4PRED_FLAG_HAS_D2: u32 = 1 << 0;
pub const MAX_PREDICTOR_RANK: usize = 256;
pub const DEFAULT_PREDICTOR_RANK: usize = 128;
pub const MAX_PREDICTOR_HORIZON: usize = 5;
pub const DEFAULT_PREDICTOR_HORIZON: usize = 5;

/// Quantized `Q8_0` output head predicting Top-8 experts for one future offset `d ∈ 1..=5`.
#[derive(Clone)]
pub struct HorizonHeadQ8 {
    pub w2_q8: Vec<u8>, // [num_experts, rank] Q8_0
    pub b2: Vec<f32>,   // [num_experts]
}

impl HorizonHeadQ8 {
    pub fn from_f32(num_experts: usize, rank: usize, w2: &[f32], b2: &[f32]) -> Self {
        assert_eq!(rank % 32, 0);
        assert_eq!(w2.len(), num_experts * rank);
        assert_eq!(b2.len(), num_experts);
        let w2_row_bytes = (rank / 32) * 34;
        let mut w2_q8 = vec![0u8; num_experts * w2_row_bytes];
        for e in 0..num_experts {
            quantize_row_f32_to_q8_0(
                &w2[e * rank..(e + 1) * rank],
                &mut w2_q8[e * w2_row_bytes..(e + 1) * w2_row_bytes],
            );
        }
        Self {
            w2_q8,
            b2: b2.to_vec(),
        }
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.w2_q8.len() + self.b2.len() * 4
    }
}

/// Single-layer `Q8_0` weights with one shared bottleneck `(W1, b1)` and `1..=5` horizon heads (`d=1..=H`).
#[derive(Clone)]
pub struct LayerPredictorQ8 {
    pub w1_q8: Vec<u8>,            // [rank, hidden_size] Q8_0
    pub b1: Vec<f32>,              // [rank]
    pub heads: Vec<HorizonHeadQ8>, // heads[h] predicts Layer `l + 1 + h` (`h = 0..n_heads`)
}

impl LayerPredictorQ8 {
    /// Quantizes FP32 layer predictor weights `[R, D]` + `1..=5` horizon heads `[E, R]` into bit-exact `Q8_0`.
    pub fn from_f32_horizon(
        hidden_size: usize,
        num_experts: usize,
        rank: usize,
        w1: &[f32],
        b1: &[f32],
        head_weights: &[(&[f32], &[f32])],
    ) -> Self {
        assert_eq!(hidden_size % 32, 0);
        assert_eq!(rank % 32, 0);
        assert_eq!(w1.len(), rank * hidden_size);
        assert_eq!(b1.len(), rank);
        assert!(!head_weights.is_empty() && head_weights.len() <= MAX_PREDICTOR_HORIZON);

        let w1_row_bytes = (hidden_size / 32) * 34;
        let mut w1_q8 = vec![0u8; rank * w1_row_bytes];
        for r in 0..rank {
            quantize_row_f32_to_q8_0(
                &w1[r * hidden_size..(r + 1) * hidden_size],
                &mut w1_q8[r * w1_row_bytes..(r + 1) * w1_row_bytes],
            );
        }

        let heads = head_weights
            .iter()
            .map(|&(w2, b2)| HorizonHeadQ8::from_f32(num_experts, rank, w2, b2))
            .collect();

        Self {
            w1_q8,
            b1: b1.to_vec(),
            heads,
        }
    }

    #[inline]
    pub fn horizon_count(&self) -> usize {
        self.heads.len().min(MAX_PREDICTOR_HORIZON)
    }

    pub fn byte_len(&self) -> usize {
        let head_bytes: usize = self.heads.iter().map(|h| h.byte_len()).sum();
        self.w1_q8.len() + self.b1.len() * 4 + head_bytes
    }
}

/// Multi-layer `Q8_0` Expert Trajectory Predictor (`~16.9 MiB` RAM for `39` layers, `rank = 128`, `horizon = 5`).
#[derive(Clone)]
pub struct ExpertTrajectoryPredictor {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_experts: usize,
    pub rank: usize,
    pub horizon: usize,
    pub layers: Vec<LayerPredictorQ8>,
}

impl ExpertTrajectoryPredictor {
    pub fn total_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.byte_len()).sum()
    }

    /// Reads file size from disk quickly so `MemoryBudgetPlan` can account for `.q4pred` RAM before allocating `Zone 1`.
    pub fn probe_ram_bytes(path: impl AsRef<Path>) -> io::Result<u64> {
        let meta = std::fs::metadata(path)?;
        Ok(meta.len())
    }

    /// Saves predictor in `Q4PR0002` multi-horizon (`1..=5`) binary format.
    pub fn save_to_file(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let f = File::create(path)?;
        let mut w = BufWriter::new(f);
        w.write_all(Q4PRED_MAGIC_V2)?;
        w.write_all(&(self.num_layers as u32).to_le_bytes())?;
        w.write_all(&(self.hidden_size as u32).to_le_bytes())?;
        w.write_all(&(self.num_experts as u32).to_le_bytes())?;
        w.write_all(&(self.rank as u32).to_le_bytes())?;
        w.write_all(&(self.horizon as u32).to_le_bytes())?;
        w.write_all(&0u32.to_le_bytes())?; // reserved

        for lp in &self.layers {
            let n_heads = lp.horizon_count() as u32;
            w.write_all(&n_heads.to_le_bytes())?;
            w.write_all(&lp.w1_q8)?;
            write_f32_slice(&mut w, &lp.b1)?;
            for head in lp.heads.iter().take(n_heads as usize) {
                w.write_all(&head.w2_q8)?;
                write_f32_slice(&mut w, &head.b2)?;
            }
        }
        w.flush()
    }

    /// Loads either `Q4PR0002` (`1..=5` horizon) or legacy `Q4PR0001` (`1..=2` horizon) `.q4pred` files.
    pub fn load_from_file(path: impl AsRef<Path>) -> io::Result<Self> {
        let f = File::open(path.as_ref())?;
        let mut r = BufReader::new(f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        let is_v2 = if &magic == Q4PRED_MAGIC_V2 {
            true
        } else if &magic == Q4PRED_MAGIC_V1 {
            false
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid .q4pred magic in {}", path.as_ref().display()),
            ));
        };

        let num_layers = read_u32_le(&mut r)? as usize;
        let hidden_size = read_u32_le(&mut r)? as usize;
        let num_experts = read_u32_le(&mut r)? as usize;
        let rank = read_u32_le(&mut r)? as usize;
        let field5 = read_u32_le(&mut r)?;
        let _reserved = read_u32_le(&mut r)?;
        let horizon = if is_v2 {
            field5 as usize
        } else if (field5 & Q4PRED_FLAG_HAS_D2) != 0 {
            2
        } else {
            1
        };

        if hidden_size != HIDDEN_SIZE
            || num_experts != NUM_EXPERTS
            || rank == 0
            || rank > MAX_PREDICTOR_RANK
            || !rank.is_multiple_of(32)
            || num_layers == 0
            || num_layers >= NUM_TRUNK_LAYERS
            || horizon == 0
            || horizon > MAX_PREDICTOR_HORIZON
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Incompatible .q4pred geometry: layers={num_layers}, hidden={hidden_size}, experts={num_experts}, rank={rank}, horizon={horizon}"
                ),
            ));
        }

        let w1_bytes = rank * (hidden_size / 32) * 34;
        let w2_bytes = num_experts * (rank / 32) * 34;
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let n_heads = if is_v2 {
                let n = read_u32_le(&mut r)? as usize;
                if n == 0 || n > MAX_PREDICTOR_HORIZON {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Invalid horizon head count {n} in .q4pred"),
                    ));
                }
                n
            } else {
                let l_has_d2 = read_u32_le(&mut r)? != 0;
                if l_has_d2 {
                    2
                } else {
                    1
                }
            };
            let mut w1_q8 = vec![0u8; w1_bytes];
            r.read_exact(&mut w1_q8)?;
            let b1 = read_f32_vec(&mut r, rank)?;
            let mut heads = Vec::with_capacity(n_heads);
            for _ in 0..n_heads {
                let mut w2_q8 = vec![0u8; w2_bytes];
                r.read_exact(&mut w2_q8)?;
                let b2 = read_f32_vec(&mut r, num_experts)?;
                heads.push(HorizonHeadQ8 { w2_q8, b2 });
            }
            layers.push(LayerPredictorQ8 { w1_q8, b1, heads });
        }

        Ok(Self {
            num_layers,
            hidden_size,
            num_experts,
            rank,
            horizon,
            layers,
        })
    }

    /// Evaluates single-row logits for ALL `n_heads` (`1..=5`) future offsets `l+1 .. l+n_heads`
    /// using one shared NEON `Q8_0` bottleneck pass (zero heap allocations!).
    pub fn predict_single_horizon_logits_into(
        &self,
        layer_idx: usize,
        h_row: &[f32; HIDDEN_SIZE],
        x_q8: &mut [ActQ8Block; HIDDEN_SIZE / 32],
        out_logits: &mut [[f32; NUM_EXPERTS]; MAX_PREDICTOR_HORIZON],
    ) -> usize {
        let lp = &self.layers[layer_idx];
        let n_heads = lp.horizon_count();
        let rank = self.rank;
        let mut z = [0.0f32; MAX_PREDICTOR_RANK];
        let mut z_q8 = [ActQ8Block {
            qs: [0; 32],
            d: 0.0,
            sum_q: 0,
        }; MAX_PREDICTOR_RANK / 32];

        quantize_row_q8(h_row, x_q8);
        gemv_quant_neon(
            GgmlType::Q8_0,
            &lp.w1_q8,
            HIDDEN_SIZE,
            rank,
            h_row,
            x_q8,
            &mut z[..rank],
        );
        for i in 0..rank {
            let v = z[i] + lp.b1[i];
            z[i] = v / (1.0f32 + (-v).exp());
        }
        quantize_row_q8(&z[..rank], &mut z_q8[..rank / 32]);

        for (h, head) in lp.heads.iter().take(n_heads).enumerate() {
            gemv_quant_neon(
                GgmlType::Q8_0,
                &head.w2_q8,
                rank,
                NUM_EXPERTS,
                &z[..rank],
                &z_q8[..rank / 32],
                &mut out_logits[h],
            );
            for e in 0..NUM_EXPERTS {
                out_logits[h][e] += head.b2[e];
            }
        }
        n_heads
    }

    /// Computes calibrated batch inclusion probabilities `P(expert e needed by >= 1 token in batch)`
    /// across ALL `n_heads` (`1..=5`) future layers (`il + 1 .. il + n_heads`) in one zero-alloc pass!
    /// Parallelizes across Apple Silicon P-cores via `neon_parallel_for` when `h_rows.len() >= 2`
    /// (reducing `rank = 256` 5-token predict from `~0.40 ms` down to `~0.09 ms/layer` inside Wave B!).
    pub fn predict_batch_horizon_probs_into(
        &self,
        layer_idx: usize,
        h_rows: &[[f32; HIDDEN_SIZE]],
        x_q8: &mut [ActQ8Block; HIDDEN_SIZE / 32],
        out_probs: &mut [[f32; NUM_EXPERTS]; MAX_PREDICTOR_HORIZON],
    ) -> usize {
        if layer_idx >= self.layers.len() || h_rows.is_empty() {
            return 0;
        }
        let n_heads = self.layers[layer_idx].horizon_count();
        let n_toks = h_rows.len().min(MAX_BATCH);
        let mut miss = [[1.0f32; NUM_EXPERTS]; MAX_PREDICTOR_HORIZON];

        if n_toks == 1 {
            let mut logits = [[0.0f32; NUM_EXPERTS]; MAX_PREDICTOR_HORIZON];
            let got =
                self.predict_single_horizon_logits_into(layer_idx, &h_rows[0], x_q8, &mut logits);
            for h in 0..got {
                for e in 0..NUM_EXPERTS {
                    out_probs[h][e] = fast_sigmoid(logits[h][e]);
                }
            }
            return n_heads;
        }

        // Stack-resident `[MAX_BATCH][MAX_PREDICTOR_HORIZON][NUM_EXPERTS]` (`40 KiB`, 0 heap allocs):
        // each P-core worker writes exclusively to its own disjoint token slot `ti`.
        let mut per_tok_logits = [[[0.0f32; NUM_EXPERTS]; MAX_PREDICTOR_HORIZON]; MAX_BATCH];
        let out_base_addr = per_tok_logits.as_mut_ptr() as usize;
        neon_parallel_for(n_toks, |ti| {
            let mut x_q8_local = [ActQ8Block {
                qs: [0; 32],
                d: 0.0,
                sum_q: 0,
            }; HIDDEN_SIZE / 32];
            // SAFETY: Each `ti` in `0..n_toks` (`<= MAX_BATCH`) is uniquely claimed by one worker,
            // so `&mut *dst_ptr` points to a strictly disjoint `[f32; NUM_EXPERTS]; MAX_PREDICTOR_HORIZON]` slot.
            let dst_slot = unsafe {
                &mut *((out_base_addr as *mut [[f32; NUM_EXPERTS]; MAX_PREDICTOR_HORIZON]).add(ti))
            };
            let _ = self.predict_single_horizon_logits_into(
                layer_idx,
                &h_rows[ti],
                &mut x_q8_local,
                dst_slot,
            );
        });

        for tok_logits in &per_tok_logits[..n_toks] {
            for h in 0..n_heads {
                let row = &tok_logits[h];
                let mrow = &mut miss[h];
                for e in 0..NUM_EXPERTS {
                    mrow[e] *= 1.0f32 - fast_sigmoid(row[e]);
                }
            }
        }
        for h in 0..n_heads {
            for e in 0..NUM_EXPERTS {
                out_probs[h][e] = 1.0f32 - miss[h][e];
            }
        }
        n_heads
    }
}

#[inline]
pub(crate) fn fast_sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        let z = (-x).exp();
        1.0f32 / (1.0f32 + z)
    } else {
        let z = x.exp();
        z / (1.0f32 + z)
    }
}

fn write_f32_slice(w: &mut impl Write, vals: &[f32]) -> io::Result<()> {
    for &v in vals {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_u32_le(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_f32_vec(r: &mut impl Read, n: usize) -> io::Result<Vec<f32>> {
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw)?;
    let mut out = Vec::with_capacity(n);
    for c in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q4pred_roundtrip_and_q8_parity() {
        let rank = 64usize;
        let horizon = MAX_PREDICTOR_HORIZON;
        let mut w1 = vec![0.0f32; rank * HIDDEN_SIZE];
        let mut b1 = vec![0.0f32; rank];
        let mut w2s = vec![vec![0.0f32; NUM_EXPERTS * rank]; horizon];
        let mut b2s = vec![vec![0.0f32; NUM_EXPERTS]; horizon];

        // Deterministic pseudo-random weights across all 5 horizon heads
        let mut s = 0xCAFE_BABEu64;
        let mut next_f = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((s >> 33) as f32) / (u32::MAX as f32) - 0.5) * 0.1
        };
        for v in &mut w1 {
            *v = next_f();
        }
        for v in &mut b1 {
            *v = next_f();
        }
        for h in 0..horizon {
            for v in &mut w2s[h] {
                *v = next_f();
            }
            for v in &mut b2s[h] {
                *v = next_f() * 2.0 - 2.0;
            }
        }

        let head_refs: Vec<(&[f32], &[f32])> = (0..horizon)
            .map(|h| (w2s[h].as_slice(), b2s[h].as_slice()))
            .collect();
        let lp = LayerPredictorQ8::from_f32_horizon(
            HIDDEN_SIZE,
            NUM_EXPERTS,
            rank,
            &w1,
            &b1,
            &head_refs,
        );
        let pred = ExpertTrajectoryPredictor {
            num_layers: 1,
            hidden_size: HIDDEN_SIZE,
            num_experts: NUM_EXPERTS,
            rank,
            horizon,
            layers: vec![lp],
        };

        let tmp_path = std::env::temp_dir().join("qwen4_test_predictor_v2_roundtrip.q4pred");
        pred.save_to_file(&tmp_path).expect("save .q4pred v2");
        let loaded = ExpertTrajectoryPredictor::load_from_file(&tmp_path).expect("load .q4pred v2");
        let _ = std::fs::remove_file(&tmp_path);

        assert_eq!(loaded.rank, rank);
        assert_eq!(loaded.num_layers, 1);
        assert_eq!(loaded.horizon, horizon);
        assert_eq!(loaded.layers[0].horizon_count(), horizon);

        let mut h = [0.0f32; HIDDEN_SIZE];
        for (i, v) in h.iter_mut().enumerate() {
            *v = ((i as f32) * 0.017).sin() * 0.8;
        }

        // Reference FP32 forward pass across all 5 horizon heads
        let mut z_ref = vec![0.0f32; rank];
        for r in 0..rank {
            let mut acc = b1[r];
            for c in 0..HIDDEN_SIZE {
                acc += w1[r * HIDDEN_SIZE + c] * h[c];
            }
            z_ref[r] = acc / (1.0 + (-acc).exp());
        }

        let mut x_q8 = [ActQ8Block {
            qs: [0; 32],
            d: 0.0,
            sum_q: 0,
        }; HIDDEN_SIZE / 32];
        let mut out_q8 = [[0.0f32; NUM_EXPERTS]; MAX_PREDICTOR_HORIZON];
        let got_h = loaded.predict_single_horizon_logits_into(0, &h, &mut x_q8, &mut out_q8);
        assert_eq!(got_h, horizon);

        for hop in 0..horizon {
            let mut dot = 0.0f64;
            let mut n1 = 0.0f64;
            let mut n2 = 0.0f64;
            for e in 0..NUM_EXPERTS {
                let mut acc = b2s[hop][e];
                for r in 0..rank {
                    acc += w2s[hop][e * rank + r] * z_ref[r];
                }
                dot += (acc as f64) * (out_q8[hop][e] as f64);
                n1 += (acc as f64) * (acc as f64);
                n2 += (out_q8[hop][e] as f64) * (out_q8[hop][e] as f64);
            }
            let cos = dot / (n1.sqrt() * n2.sqrt());
            assert!(
                cos > 0.999,
                "Q8_0 predictor parity cosine too low on hop d={}: {cos:.6}",
                hop + 1
            );
        }
    }
}
