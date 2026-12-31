use super::*;
use std::thread;

/// Reusable WR Taylor mean for contiguous, ordered strata with two PSUs each.
/// Keep the two sums separate until the overall ratio is known.
pub struct PairedMean<'a> {
    y: &'a [f64],
    w: &'a [f64],
    pairs: Vec<Pair>,
    packed: Option<Packed>,
}
#[derive(Default)]
struct Pair {
    bounds: [usize; 3],
    totals: [[f64; 2]; 2],
}

fn sums(y: &[f64], w: &[f64]) -> [f64; 2] {
    let mut mass = [0.; 8];
    let mut total = [0.; 8];
    let (ys, tail_y) = y.as_chunks::<8>();
    let (ws, tail_w) = w.as_chunks::<8>();
    for (x, v) in ys.iter().zip(ws) {
        for i in 0..8 {
            mass[i] += v[i];
            total[i] += x[i] * v[i];
        }
    }
    let (a, tail_y) = tail_y.as_chunks::<4>();
    let (b, tail_w) = tail_w.as_chunks::<4>();
    if let (Some(x), Some(v)) = (a.first(), b.first()) {
        for i in 0..4 {
            mass[i] += v[i];
            total[i] += x[i] * v[i];
        }
    }
    for (&x, &v) in tail_y.iter().zip(tail_w) {
        mass[0] += v;
        total[0] = x.mul_add(v, total[0]);
    }
    let reduce = |s: [f64; 8]| ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
    [reduce(mass), reduce(total)]
}

// At most 64 products enter each u32 lane before widening. Check
// both that bound and exact representability of the final sums in f64.
struct Packed {
    y: Vec<u32>,
    w: Vec<u32>,
}
fn pack(y: &[f64], w: &[f64]) -> Option<Packed> {
    let mut rows = Packed {
        y: Vec::with_capacity(y.len()),
        w: Vec::with_capacity(w.len()),
    };
    let (mut ymax, mut wmax) = (1, 0);
    for (&x, &v) in y.iter().zip(w) {
        let (a, b) = (x as u32, v as u32);
        if x != a as f64 || v != b as f64 {
            return None;
        }
        ymax = ymax.max(a);
        wmax = wmax.max(b);
        rows.y.push(a);
        rows.w.push(b);
    }
    let largest = ymax.checked_mul(wmax)?;
    if largest > u32::MAX / 64 || (largest as u128) * w.len() as u128 > (1 << 53) {
        return None;
    }
    Some(rows)
}
fn counts(rows: &Packed, start: usize, end: usize) -> [f64; 2] {
    let mut s = 0u64;
    let mut t = 0u64;
    let (ys, tail_y) = rows.y[start..end].as_chunks::<16>();
    let (ws, tail_w) = rows.w[start..end].as_chunks::<16>();
    for (xs, vs) in ys.chunks(64).zip(ws.chunks(64)) {
        let mut a = [0u32; 16];
        let mut b = [0u32; 16];
        for (x, v) in xs.iter().zip(vs) {
            for i in 0..16 {
                a[i] += v[i];
                b[i] += x[i] * v[i];
            }
        }
        for i in 0..16 {
            s += a[i] as u64;
            t += b[i] as u64;
        }
    }
    for (&x, &v) in tail_y.iter().zip(tail_w) {
        s += v as u64;
        t += x as u64 * v as u64;
    }
    [s as f64, t as f64]
}

impl<'a> PairedMean<'a> {
    /// Return None for other layouts so callers can use Design::taylor.
    pub fn new(h: &[u64], u: &[u64], w: &'a [f64], y: &'a [f64]) -> Option<Self> {
        let n = h.len();
        if n == 0 || u.len() != n || y.len() != n || w.len() != n || !finite(y) || mass(w).is_err()
        {
            return None;
        }
        let mut pairs = Vec::new();
        let mut start = 0;
        while start < n {
            let mut mid = start + 1;
            while mid < n && h[mid] == h[start] && u[mid] == u[start] {
                mid += 1;
            }
            if mid == n || h[mid] != h[start] {
                return None;
            }
            let mut end = mid + 1;
            while end < n && h[end] == h[start] && u[end] == u[mid] {
                end += 1;
            }
            if end < n && h[end] <= h[start] {
                return None;
            }
            pairs.push(Pair {
                bounds: [start, mid, end],
                ..Pair::default()
            });
            start = end;
        }
        Some(Self {
            y,
            w,
            pairs,
            packed: pack(y, w),
        })
    }
    pub fn df(&self) -> usize {
        self.pairs.len()
    }

    /// Returns (mean, variance). Only worker startup requires allocation.
    pub fn estimate(&mut self, workers: usize) -> Result<(f64, f64)> {
        require(workers > 0, "zero workers")?;
        let work = |pairs: &mut [Pair]| {
            for p in pairs {
                let [a, b, c] = p.bounds;
                p.totals = if let Some(rows) = &self.packed {
                    [counts(rows, a, b), counts(rows, b, c)]
                } else {
                    [
                        sums(&self.y[a..b], &self.w[a..b]),
                        sums(&self.y[b..c], &self.w[b..c]),
                    ]
                };
            }
        };
        if workers == 1 {
            work(&mut self.pairs);
        } else {
            let block = self.pairs.len().div_ceil(workers);
            thread::scope(|scope| {
                let (first, rest) = self.pairs.split_at_mut(block);
                for chunk in rest.chunks_mut(block) {
                    scope.spawn(move || work(chunk));
                }
                work(first);
            });
        }
        let (mut mass, mut total) = (0., 0.);
        for pair in &self.pairs {
            for [s, t] in pair.totals {
                mass += s;
                total += t;
            }
        }
        let point = total / mass;
        let mut var = 0.;
        for pair in &self.pairs {
            let [[s, t], [v, z]] = pair.totals;
            let diff = ((t - z) - point * (s - v)) / mass;
            var += diff * diff;
        }
        require(point.is_finite() && var.is_finite(), "paired mean overflow")?;
        Ok((point, var))
    }
}
