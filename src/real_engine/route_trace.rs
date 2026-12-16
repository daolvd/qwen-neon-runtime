//! Opt-in routing trace for offline cache/predictor analysis.
//!
//! Enabled only when the `QWEN4_ROUTE_TRACE` environment variable names an output file; otherwise every
//! call is a single `OnceLock` read. One TSV line is written per `(pass, layer)`:
//! `pass \t layer \t n_tok \t e0,..,e7|p0,..,p7 \t ...` (one Top-8 group per batch token, sorted by descending
//! router logit; `p` is the softmax over those 8 logits, i.e. the gate weights the engine uses).
//! Used by `src/bin/route_sim.rs`.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::{Mutex, OnceLock};

use super::config::{NUM_EXPERTS, NUM_TRUNK_LAYERS, TOP_K_EXPERTS};

pub const TRACE_ENV: &str = "QWEN4_ROUTE_TRACE";

struct Sink {
    out: BufWriter<File>,
    pass: u64,
}

static SINK: OnceLock<Option<Mutex<Sink>>> = OnceLock::new();

fn sink() -> &'static Option<Mutex<Sink>> {
    SINK.get_or_init(|| {
        let path = std::env::var(TRACE_ENV).ok()?;
        let file = File::create(&path).ok()?;
        eprintln!("  [RouteTrace] Writing routing trace to `{path}`");
        Some(Mutex::new(Sink {
            out: BufWriter::new(file),
            pass: 0,
        }))
    })
}

/// Records the Top-8 experts of every batch token for `layer`. `layer == 0` starts a new pass.
pub fn record(layer: usize, n_batch: usize, router_logits: &[f32]) {
    let Some(lock) = sink().as_ref() else { return };
    let Ok(mut s) = lock.lock() else { return };
    if layer == 0 {
        s.pass += 1;
    }
    let pass = s.pass;
    let _ = write!(s.out, "{pass}\t{layer}\t{n_batch}");
    for tok in 0..n_batch {
        let row = &router_logits[tok * NUM_EXPERTS..(tok + 1) * NUM_EXPERTS];
        let mut top_e = [0usize; TOP_K_EXPERTS];
        let mut top_v = [f32::NEG_INFINITY; TOP_K_EXPERTS];
        for (e, &v) in row.iter().enumerate() {
            if v > top_v[TOP_K_EXPERTS - 1] {
                let mut p = TOP_K_EXPERTS - 1;
                while p > 0 && v > top_v[p - 1] {
                    top_v[p] = top_v[p - 1];
                    top_e[p] = top_e[p - 1];
                    p -= 1;
                }
                top_v[p] = v;
                top_e[p] = e;
            }
        }
        let _ = write!(s.out, "\t");
        for (i, e) in top_e.iter().enumerate() {
            let _ = if i == 0 {
                write!(s.out, "{e}")
            } else {
                write!(s.out, ",{e}")
            };
        }
        let mut probs = [0.0f32; TOP_K_EXPERTS];
        let mut sum = 0.0f32;
        for i in 0..TOP_K_EXPERTS {
            probs[i] = (top_v[i] - top_v[0]).exp();
            sum += probs[i];
        }
        let inv = 1.0 / sum.max(1e-20);
        for (i, p) in probs.iter().enumerate() {
            let _ = write!(s.out, "{}{:.5}", if i == 0 { "|" } else { "," }, p * inv);
        }
    }
    let _ = writeln!(s.out);
    if layer + 1 == NUM_TRUNK_LAYERS {
        let _ = s.out.flush();
    }
}
