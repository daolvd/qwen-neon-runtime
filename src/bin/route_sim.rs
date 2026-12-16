//! Offline expert-cache simulator over a routing trace written with `QWEN4_ROUTE_TRACE`.
//!
//! Replays the per-(pass, layer) expert working sets against several cache policies and the Belady
//! optimum (clairvoyant, with bypass) so a policy can be judged against the achievable upper bound.
//! Zero external dependencies; standalone from the engine.
//!
//! Usage: `route_sim <trace.tsv> --slots N [--expert-kib K] [--tok-per-pass F] [--head-rank R]`

use std::collections::HashMap;
use std::env;
use std::fs;

/// Default `Zone 1` expert slab size used only when `--expert-kib` is absent (override with the flag).
const DEFAULT_EXPERT_KIB: f64 = 2256.0;
const DEFAULT_HEAD_RANK: usize = 4;

#[derive(Clone, Copy)]
struct Access {
    key: u32, // layer * 256 + expert
    best_rank: u8,
}

struct Pass {
    n_batch: usize,
    accesses: Vec<Access>, // ordered by layer, unique per (layer, expert)
}

fn parse_trace(path: &str, max_tok: usize) -> Result<Vec<Pass>, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    let mut passes: Vec<Pass> = Vec::new();
    let mut cur_pass = 0u64;
    for line in text.lines() {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 4 {
            continue;
        }
        let pass: u64 = f[0].parse().map_err(|_| "bad pass")?;
        let layer: u32 = f[1].parse().map_err(|_| "bad layer")?;
        let n_tok: usize = f[2].parse().map_err(|_| "bad n_tok")?;
        if passes.is_empty() || pass != cur_pass {
            passes.push(Pass {
                n_batch: n_tok.min(max_tok),
                accesses: Vec::new(),
            });
            cur_pass = pass;
        }
        let mut best: HashMap<u32, u8> = HashMap::new();
        for grp in f[3..].iter().take(n_tok.min(max_tok)) {
            let experts = grp.split('|').next().unwrap_or("");
            for (rank, e) in experts.split(',').enumerate() {
                let e: u32 = e.parse().map_err(|_| "bad expert")?;
                let slot = best.entry(e).or_insert(u8::MAX);
                *slot = (*slot).min(rank as u8);
            }
        }
        let mut ids: Vec<u32> = best.keys().copied().collect();
        ids.sort_unstable();
        let p = passes.last_mut().unwrap();
        for e in ids {
            p.accesses.push(Access {
                key: layer * 256 + e,
                best_rank: best[&e],
            });
        }
    }
    Ok(passes)
}

#[derive(Default, Clone, Copy)]
struct Stats {
    hits: u64,
    misses: u64,
    warm_hits: u64,
    warm_misses: u64,
}

trait Policy {
    fn name(&self) -> String;
    /// Returns `true` on hit. `now` is a global access counter; `idx` indexes the flat access list.
    fn access(&mut self, idx: usize, a: Access) -> bool;
}

// ---- LRU with optional head-only admission -------------------------------------------------------
struct Lru {
    cap: usize,
    admit_rank: usize,
    tick: u64,
    map: HashMap<u32, u64>,
}
impl Policy for Lru {
    fn name(&self) -> String {
        if self.admit_rank >= 8 {
            "LRU (admit all)".into()
        } else {
            format!("LRU (admit rank<{})", self.admit_rank)
        }
    }
    fn access(&mut self, _idx: usize, a: Access) -> bool {
        self.tick += 1;
        if let Some(t) = self.map.get_mut(&a.key) {
            *t = self.tick;
            return true;
        }
        if (a.best_rank as usize) < self.admit_rank {
            if self.map.len() >= self.cap {
                let victim = *self.map.iter().min_by_key(|(_, &t)| t).unwrap().0;
                self.map.remove(&victim);
            }
            self.map.insert(a.key, self.tick);
        }
        false
    }
}

// ---- GDSF (equal size/cost): H = L + freq ---------------------------------------------------------
struct Gdsf {
    cap: usize,
    admit_rank: usize,
    l: f64,
    map: HashMap<u32, (f64, f64)>, // key -> (freq, H)
}
impl Policy for Gdsf {
    fn name(&self) -> String {
        if self.admit_rank >= 8 {
            "GDSF (admit all)".into()
        } else {
            format!("GDSF (admit rank<{})", self.admit_rank)
        }
    }
    fn access(&mut self, _idx: usize, a: Access) -> bool {
        if let Some(e) = self.map.get_mut(&a.key) {
            e.0 += 1.0;
            e.1 = self.l + e.0;
            return true;
        }
        if (a.best_rank as usize) < self.admit_rank {
            if self.map.len() >= self.cap {
                let (vk, vh) = self
                    .map
                    .iter()
                    .min_by(|x, y| x.1 .1.partial_cmp(&y.1 .1).unwrap())
                    .map(|(k, v)| (*k, v.1))
                    .unwrap();
                self.l = vh;
                self.map.remove(&vk);
            }
            self.map.insert(a.key, (1.0, self.l + 1.0));
        }
        false
    }
}

// ---- Static head/tail split (two LRU pools) --------------------------------------------------------
struct Split {
    head: Lru,
    tail: Lru,
    head_rank: usize,
    label: String,
}
impl Policy for Split {
    fn name(&self) -> String {
        self.label.clone()
    }
    fn access(&mut self, idx: usize, a: Access) -> bool {
        if (a.best_rank as usize) < self.head_rank {
            self.head.access(idx, a)
        } else {
            self.tail.access(idx, a)
        }
    }
}

// ---- Belady (clairvoyant, with bypass) -------------------------------------------------------------
struct Belady {
    cap: usize,
    next_use: Vec<usize>, // per access index: index of next access to same key (usize::MAX = never)
    keys: Vec<u32>,
    map: HashMap<u32, usize>, // key -> next use index
}
impl Belady {
    fn new(flat: &[Access], cap: usize) -> Self {
        let mut next_use = vec![usize::MAX; flat.len()];
        let mut last: HashMap<u32, usize> = HashMap::new();
        for i in (0..flat.len()).rev() {
            if let Some(&n) = last.get(&flat[i].key) {
                next_use[i] = n;
            }
            last.insert(flat[i].key, i);
        }
        Self {
            cap,
            next_use,
            keys: flat.iter().map(|a| a.key).collect(),
            map: HashMap::new(),
        }
    }
}
impl Policy for Belady {
    fn name(&self) -> String {
        "Belady optimum (clairvoyant)".into()
    }
    fn access(&mut self, idx: usize, a: Access) -> bool {
        let nu = self.next_use[idx];
        let _ = &self.keys;
        if let Some(v) = self.map.get_mut(&a.key) {
            *v = nu;
            return true;
        }
        if nu == usize::MAX {
            return false; // never reused: bypass
        }
        if self.map.len() >= self.cap {
            let (vk, vn) = self
                .map
                .iter()
                .max_by_key(|(_, &n)| n)
                .map(|(k, n)| (*k, *n))
                .unwrap();
            if vn <= nu {
                return false; // newcomer is needed later than everything cached: bypass
            }
            self.map.remove(&vk);
        }
        self.map.insert(a.key, nu);
        false
    }
}

fn run(policy: &mut dyn Policy, passes: &[Pass]) -> Stats {
    let mut s = Stats::default();
    let warm_from = passes.len() / 2;
    let mut idx = 0usize;
    for (pi, p) in passes.iter().enumerate() {
        for &a in &p.accesses {
            let hit = policy.access(idx, a);
            idx += 1;
            let warm = pi >= warm_from;
            if hit {
                s.hits += 1;
                if warm {
                    s.warm_hits += 1;
                }
            } else {
                s.misses += 1;
                if warm {
                    s.warm_misses += 1;
                }
            }
        }
    }
    s
}

fn flag<T: std::str::FromStr>(args: &[String], name: &str) -> Option<T> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let Some(path) = args.get(1).filter(|a| !a.starts_with("--")) else {
        eprintln!("usage: route_sim <trace.tsv> --slots N [--expert-kib K] [--tok-per-pass F] [--head-rank R]");
        std::process::exit(2);
    };
    let Some(slots) = flag::<usize>(&args, "--slots") else {
        eprintln!("--slots N is required (total Zone 1 expert slots, e.g. from the RAM planner)");
        std::process::exit(2);
    };
    let expert_kib: f64 = flag(&args, "--expert-kib").unwrap_or(DEFAULT_EXPERT_KIB);
    let tok_per_pass: f64 = flag(&args, "--tok-per-pass").unwrap_or(1.0);
    let head_rank: usize = flag(&args, "--head-rank").unwrap_or(DEFAULT_HEAD_RANK);

    let passes = parse_trace(path, usize::MAX).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1)
    });
    let flat: Vec<Access> = passes
        .iter()
        .flat_map(|p| p.accesses.iter().copied())
        .collect();
    let n_pass = passes.len();
    let n_layers = flat
        .iter()
        .map(|a| a.key / 256)
        .max()
        .map_or(1, |m| m as usize + 1);
    let avg_batch = passes.iter().map(|p| p.n_batch).sum::<usize>() as f64 / n_pass.max(1) as f64;
    let uniq = flat.len() as f64 / n_pass.max(1) as f64;
    println!(
        "trace: {n_pass} passes | avg batch {avg_batch:.2} tok | unique expert accesses/pass {uniq:.0} ({:.1} per layer) | slots {slots} | expert {expert_kib:.0} KiB",
        uniq / n_layers as f64
    );
    println!(
        "{:<34} {:>8} {:>9} {:>12} {:>12}",
        "policy", "hit%", "warm hit%", "MiB/pass", "MiB/tok*"
    );

    let head_slots = (slots * 3) / 4;
    let mut policies: Vec<Box<dyn Policy>> = vec![
        Box::new(Lru {
            cap: slots,
            admit_rank: 8,
            tick: 0,
            map: HashMap::new(),
        }),
        Box::new(Gdsf {
            cap: slots,
            admit_rank: 8,
            l: 0.0,
            map: HashMap::new(),
        }),
        Box::new(Lru {
            cap: slots,
            admit_rank: head_rank,
            tick: 0,
            map: HashMap::new(),
        }),
        Box::new(Gdsf {
            cap: slots,
            admit_rank: head_rank,
            l: 0.0,
            map: HashMap::new(),
        }),
        Box::new(Split {
            head: Lru {
                cap: head_slots,
                admit_rank: 8,
                tick: 0,
                map: HashMap::new(),
            },
            tail: Lru {
                cap: slots - head_slots,
                admit_rank: 8,
                tick: 0,
                map: HashMap::new(),
            },
            head_rank,
            label: format!("Split 75/25 head<{head_rank} / tail"),
        }),
        Box::new(Belady::new(&flat, slots)),
    ];
    for p in policies.iter_mut() {
        let s = run(p.as_mut(), &passes);
        let tot = (s.hits + s.misses).max(1) as f64;
        let wtot = (s.warm_hits + s.warm_misses).max(1) as f64;
        let mib_pass = s.misses as f64 * expert_kib / 1024.0 / n_pass.max(1) as f64;
        println!(
            "{:<34} {:>7.1}% {:>8.1}% {:>12.1} {:>12.1}",
            p.name(),
            100.0 * s.hits as f64 / tot,
            100.0 * s.warm_hits as f64 / wtot,
            mib_pass,
            mib_pass / tok_per_pass
        );
    }
    println!("* MiB/tok = MiB/pass / --tok-per-pass (accepted tokens per pass, default 1.0)");

    predictor_report(&passes, n_layers, slots / n_layers.max(1), head_rank);
    draft_sweep(path, slots, expert_kib, avg_batch, tok_per_pass);
    dynk_report(path, slots, expert_kib, tok_per_pass);
}

// ======================= Dynamic top-k: drop low-gate-weight tail experts ==============================

/// Threshold sweep on the renormalised gate weight `p` (softmax over the 8 selected logits).
const DYNK_EPS: [f32; 6] = [0.0, 0.01, 0.02, 0.04, 0.08, 0.15];
/// Ranks that are always kept regardless of weight (the dynamic cut only applies beyond this).
const DYNK_MIN_KEEP: [usize; 2] = [4, 2];

fn dynk_report(path: &str, slots: usize, expert_kib: f64, tok_per_pass: f64) {
    let Ok(text) = fs::read_to_string(path) else {
        return;
    };
    if !text.lines().take(1).any(|l| l.contains('|')) {
        println!("\n(dynamic top-k: trace has no gate weights; re-record with the current engine)");
        return;
    }
    println!("\n== Dynamic top-k (drop rank>=m experts with gate weight p < eps) ==");
    println!(
        "{:>3} {:>6} {:>8} {:>10} {:>10} {:>9} {:>8} {:>10} {:>10}",
        "m", "eps", "k/tok", "dropMass", "dropP99", "uniq/pass", "hit%", "MiB/pass", "MiB/tok*"
    );
    for &m in &DYNK_MIN_KEEP {
        for &eps in &DYNK_EPS {
            let mut passes: Vec<Pass> = Vec::new();
            let mut cur = 0u64;
            let (mut kept_sum, mut tok_n) = (0u64, 0u64);
            let mut drops: Vec<f32> = Vec::new();
            for line in text.lines() {
                let f: Vec<&str> = line.split('\t').collect();
                if f.len() < 4 {
                    continue;
                }
                let (Ok(pass), Ok(layer), Ok(n_tok)) = (
                    f[0].parse::<u64>(),
                    f[1].parse::<u32>(),
                    f[2].parse::<usize>(),
                ) else {
                    continue;
                };
                if passes.is_empty() || pass != cur {
                    passes.push(Pass {
                        n_batch: n_tok,
                        accesses: Vec::new(),
                    });
                    cur = pass;
                }
                let mut best: HashMap<u32, u8> = HashMap::new();
                for grp in f[3..].iter().take(n_tok) {
                    let mut it = grp.split('|');
                    let (Some(es), Some(ps)) = (it.next(), it.next()) else {
                        continue;
                    };
                    let ps: Vec<f32> = ps.split(',').filter_map(|v| v.parse().ok()).collect();
                    let mut dropped = 0.0f32;
                    for (rank, e) in es.split(',').enumerate() {
                        let Ok(e) = e.parse::<u32>() else { continue };
                        let pw = ps.get(rank).copied().unwrap_or(0.0);
                        if rank < m || pw >= eps {
                            let slot = best.entry(e).or_insert(u8::MAX);
                            *slot = (*slot).min(rank as u8);
                            kept_sum += 1;
                        } else {
                            dropped += pw;
                        }
                    }
                    tok_n += 1;
                    drops.push(dropped);
                }
                let mut ids: Vec<u32> = best.keys().copied().collect();
                ids.sort_unstable();
                let p = passes.last_mut().unwrap();
                for e in ids {
                    p.accesses.push(Access {
                        key: layer * 256 + e,
                        best_rank: best[&e],
                    });
                }
            }
            if passes.is_empty() {
                return;
            }
            let mut lru = Lru {
                cap: slots,
                admit_rank: 8,
                tick: 0,
                map: HashMap::new(),
            };
            let st = run(&mut lru, &passes);
            let tot = (st.hits + st.misses).max(1) as f64;
            let mib_pass = st.misses as f64 * expert_kib / 1024.0 / passes.len() as f64;
            let uniq =
                passes.iter().map(|p| p.accesses.len()).sum::<usize>() as f64 / passes.len() as f64;
            drops.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mean_drop = drops.iter().sum::<f32>() / drops.len().max(1) as f32;
            let p99 = drops[(drops.len() * 99 / 100).min(drops.len() - 1)];
            println!(
                "{:>3} {:>6.2} {:>8.2} {:>10.4} {:>10.4} {:>9.0} {:>7.1}% {:>10.1} {:>10.1}",
                m,
                eps,
                kept_sum as f64 / tok_n.max(1) as f64,
                mean_drop,
                p99,
                uniq,
                100.0 * st.hits as f64 / tot,
                mib_pass,
                mib_pass / tok_per_pass
            );
        }
    }
    println!("k/tok = experts kept per token-layer (of 8); dropMass = mean gate mass removed per token-layer (proxy for output error, NOT KL).");
}

// ======================= Predictor accuracy (what a history-based prefetcher could know) ==============

const K_SWEEP: [usize; 4] = [12, 20, 28, 40];

type LayerSets = Vec<Vec<Vec<(u8, u8)>>>; // [pass][layer] -> (expert, best_rank)

fn sets_by_layer(passes: &[Pass], n_layers: usize) -> LayerSets {
    passes
        .iter()
        .map(|p| {
            let mut v: Vec<Vec<(u8, u8)>> = vec![Vec::new(); n_layers];
            for a in &p.accesses {
                v[(a.key / 256) as usize].push(((a.key % 256) as u8, a.best_rank));
            }
            v
        })
        .collect()
}

#[derive(Default, Clone, Copy)]
struct Acc {
    head_hit: u64,
    head_tot: u64,
    tail_hit: u64,
    tail_tot: u64,
    pred: u64,
    pred_hit: u64,
    n: u64,
}

impl Acc {
    fn eval(&mut self, predicted: &[u8], actual: &[(u8, u8)], head_rank: usize) {
        let mut in_pred = [false; 256];
        for &e in predicted {
            in_pred[e as usize] = true;
        }
        for &(e, r) in actual {
            let hit = in_pred[e as usize];
            if (r as usize) < head_rank {
                self.head_tot += 1;
                self.head_hit += hit as u64;
            } else {
                self.tail_tot += 1;
                self.tail_hit += hit as u64;
            }
            self.pred_hit += hit as u64;
        }
        self.pred += predicted.len() as u64;
        self.n += 1;
    }
}

fn top_k(score: &[f32; 256], k: usize, out: &mut Vec<u8>) {
    out.clear();
    let mut v: Vec<(f32, u8)> = (0..256usize)
        .filter(|&e| score[e] > 0.0)
        .map(|e| (score[e], e as u8))
        .collect();
    v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
    out.extend(v.into_iter().take(k).map(|x| x.1));
}

fn row(name: &str, k: usize, a: &Acc) {
    let pct = |h: u64, t: u64| {
        if t == 0 {
            0.0
        } else {
            100.0 * h as f64 / t as f64
        }
    };
    println!(
        "{:<26} K={:<3} head recall {:>5.1}% | tail recall {:>5.1}% | precision {:>5.1}% | predicted/layer {:>5.1}",
        name,
        k,
        pct(a.head_hit, a.head_tot),
        pct(a.tail_hit, a.tail_tot),
        pct(a.pred_hit, a.pred),
        a.pred as f64 / a.n.max(1) as f64
    );
}

fn predictor_report(passes: &[Pass], n_layers: usize, slots_per_layer: usize, head_rank: usize) {
    let sets = sets_by_layer(passes, n_layers);
    println!(
        "\n--- Predictor accuracy: which experts of an upcoming layer-access could be named in advance (slots/layer = {slots_per_layer}, head = rank<{head_rank}) ---"
    );
    let names = [
        "same layer: last pass",
        "same layer: last 2 passes",
        "same layer: EMA(rank-wt)",
        "same layer: cum. freq",
    ];
    let mut temporal = vec![vec![Acc::default(); K_SWEEP.len()]; names.len()];
    let mut buf: Vec<u8> = Vec::with_capacity(256);

    for l in 0..n_layers {
        let (mut l1, mut l2) = ([0.0f32; 256], [0.0f32; 256]);
        let (mut ema, mut freq) = ([0.0f32; 256], [0.0f32; 256]);
        for t in 0..sets.len() {
            let actual = &sets[t][l];
            if t >= 1 {
                for (ni, _) in names.iter().enumerate() {
                    let mut sc = [0.0f32; 256];
                    for e in 0..256 {
                        sc[e] = match ni {
                            0 => l1[e],
                            1 => l1[e] * 2.0 + l2[e],
                            2 => ema[e],
                            _ => freq[e],
                        };
                    }
                    for (ki, &k) in K_SWEEP.iter().enumerate() {
                        top_k(&sc, k, &mut buf);
                        temporal[ni][ki].eval(&buf, actual, head_rank);
                    }
                }
            }
            l2 = l1;
            l1 = [0.0; 256];
            for e in ema.iter_mut() {
                *e *= 0.5;
            }
            for &(e, r) in actual {
                l1[e as usize] = 1.0;
                ema[e as usize] += 1.0 / (1.0 + r as f32);
                freq[e as usize] += 1.0;
            }
        }
    }
    for (ni, name) in names.iter().enumerate() {
        for (ki, &k) in K_SWEEP.iter().enumerate() {
            row(name, k, &temporal[ni][ki]);
        }
    }

    // Cross-layer (same pass): co-activation table learned online from earlier passes only.
    let mut cooc = vec![0.0f32; n_layers * 256 * 256];
    let mut cross = vec![vec![Acc::default(); K_SWEEP.len()]; 2];
    let mut last1 = vec![[0.0f32; 256]; n_layers];
    for t in 0..sets.len() {
        for l in 1..n_layers {
            let (prev, cur) = (&sets[t][l - 1], &sets[t][l]);
            if t >= 1 {
                let mut sc = [0.0f32; 256];
                let base = (l - 1) * 256 * 256;
                for &(e, _) in prev {
                    let r = &cooc[base + e as usize * 256..base + (e as usize + 1) * 256];
                    for e2 in 0..256 {
                        sc[e2] += r[e2];
                    }
                }
                let mx = sc.iter().cloned().fold(0.0f32, f32::max).max(1.0);
                let mut sc2 = [0.0f32; 256];
                for e in 0..256 {
                    sc2[e] = sc[e] / mx + last1[l][e];
                }
                for (ki, &k) in K_SWEEP.iter().enumerate() {
                    top_k(&sc, k, &mut buf);
                    cross[0][ki].eval(&buf, cur, head_rank);
                    top_k(&sc2, k, &mut buf);
                    cross[1][ki].eval(&buf, cur, head_rank);
                }
            }
            let base = (l - 1) * 256 * 256;
            for &(e, _) in prev {
                for &(e2, _) in cur {
                    cooc[base + e as usize * 256 + e2 as usize] += 1.0;
                }
            }
        }
        for l in 0..n_layers {
            last1[l] = [0.0; 256];
            for &(e, _) in &sets[t][l] {
                last1[l][e as usize] = 1.0;
            }
        }
    }
    let cn = ["prev layer: co-activation", "prev layer co-act + last pass"];
    for (ni, name) in cn.iter().enumerate() {
        for (ki, &k) in K_SWEEP.iter().enumerate() {
            row(name, k, &cross[ni][ki]);
        }
    }
    println!("(recall = share of the next accesses that were already in the predicted top-K; precision = share of predicted that got used)");
}

// ======================= Draft-length sweep ============================================================

fn expected_tokens(a: f64, batch: f64) -> f64 {
    let whole = batch.floor() as i32;
    let mut sum = 0.0;
    for i in 0..whole {
        sum += a.powi(i);
    }
    sum + (batch - whole as f64) * a.powi(whole)
}

fn fit_accept(avg_batch: f64, tok_per_pass: f64) -> f64 {
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if expected_tokens(mid, avg_batch) < tok_per_pass {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn draft_sweep(path: &str, slots: usize, expert_kib: f64, avg_batch: f64, tok_per_pass: f64) {
    let a = fit_accept(avg_batch, tok_per_pass);
    println!(
        "\n--- Draft-length sweep (LRU, {slots} slots): truncate every pass to its first m tokens ---\n(assumes a chain-acceptance model: per-token accept {:.2} fitted so {avg_batch:.2} tok/batch -> {tok_per_pass:.2} accepted/pass; routing history is NOT re-simulated)",
        a
    );
    println!(
        "{:<4} {:>14} {:>8} {:>10} {:>12} {:>12}",
        "m", "uniq/layer", "hit%", "MiB/pass", "exp.tok/pass", "MiB/tok"
    );
    for m in 1..=6usize {
        let Ok(passes) = parse_trace(path, m) else {
            return;
        };
        let flat: Vec<Access> = passes
            .iter()
            .flat_map(|p| p.accesses.iter().copied())
            .collect();
        let n_layers = flat
            .iter()
            .map(|x| x.key / 256)
            .max()
            .map_or(1, |v| v as usize + 1);
        let mut lru = Lru {
            cap: slots,
            admit_rank: 8,
            tick: 0,
            map: HashMap::new(),
        };
        let s = run(&mut lru, &passes);
        let tot = (s.hits + s.misses).max(1) as f64;
        let mib_pass = s.misses as f64 * expert_kib / 1024.0 / passes.len().max(1) as f64;
        let et = expected_tokens(a, m as f64);
        println!(
            "{:<4} {:>14.1} {:>7.1}% {:>10.1} {:>12.2} {:>12.1}",
            m,
            flat.len() as f64 / passes.len().max(1) as f64 / n_layers as f64,
            100.0 * s.hits as f64 / tot,
            mib_pass,
            et,
            mib_pass / et
        );
    }
}
