use super::*;
use std::thread;
pub enum Method {
    Brr { fay: f64 },
    JKn,
    Bootstrap { runs: usize, seed: u64 },
}
#[derive(Clone, Copy)]
pub enum Center {
    Full,
    Average,
}
enum Factors {
    Dense(Vec<f64>),
    Delete(usize, usize, f64),
}
pub struct Replicates {
    strata: Vec<usize>,
    index: Vec<usize>,
    base: Vec<f64>,
    factors: Vec<Factors>,
    scales: Vec<f64>,
    df: usize,
    bootstrap: bool,
}
struct Rng(u64);
impl Rng {
    fn draw(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        (((x ^ (x >> 31)) as u128 * n as u128) >> 64) as usize
    }
}
impl Design {
    /// First-stage replication with lower stages carried inside each PSU.
    pub fn replicates(&self, method: Method) -> Result<Replicates> {
        let l = &self.levels[0];
        let g: Vec<_> = l.groups.iter().filter(|g| g.f < 1.).collect();
        require(
            !g.is_empty() && g.iter().all(|h| h.ids.len() > 1),
            "replication requires multiple PSUs per noncertainty stratum",
        )?;
        let mut strata = vec![0; l.count];
        for (i, h) in l.groups.iter().enumerate() {
            for &u in &h.ids {
                strata[u] = i;
            }
        }
        let mut factors = vec![];
        let mut scales = vec![];
        match method {
            Method::Brr { fay } => {
                require(
                    (0. ..1.).contains(&fay) && g.iter().all(|h| h.ids.len() == 2),
                    "BRR requires pairs and 0 <= Fay < 1",
                )?;
                let r = (g.len() + 1).next_power_of_two();
                for i in 0..r {
                    let mut a = vec![1.; l.count];
                    for (j, h) in g.iter().enumerate() {
                        let d = if (i & (j + 1)).count_ones() % 2 == 0 {
                            1.
                        } else {
                            -1.
                        } * (1. - fay)
                            * (1. - h.f).sqrt();
                        a[h.ids[0]] += d;
                        a[h.ids[1]] -= d;
                    }
                    factors.push(Factors::Dense(a));
                    scales.push(1. / (r as f64 * (1. - fay).powi(2)));
                }
            }
            Method::JKn => {
                for h in g {
                    let n = h.ids.len() as f64;
                    for &u in &h.ids {
                        factors.push(Factors::Delete(u, strata[u], n / (n - 1.)));
                        scales.push((1. - h.f) * (n - 1.) / n);
                    }
                }
            }
            Method::Bootstrap { runs, seed } => {
                require(runs > 1, "need two bootstrap replicates")?;
                let mut rng = Rng(seed);
                for _ in 0..runs {
                    let mut a = vec![1.; l.count];
                    for h in &g {
                        let n = h.ids.len();
                        let f = (1. - h.f).sqrt();
                        for &u in &h.ids {
                            a[u] = 1. - f;
                        }
                        for _ in 1..n {
                            a[h.ids[rng.draw(n)]] += f * n as f64 / (n - 1) as f64;
                        }
                    }
                    factors.push(Factors::Dense(a));
                    scales.push(1. / runs as f64);
                }
            }
        }
        Ok(Replicates {
            strata,
            index: l.index.clone(),
            base: self.w.clone(),
            factors,
            scales,
            df: self.df(),
            bootstrap: matches!(method, Method::Bootstrap { .. }),
        })
    }
}
fn parallel<T: Send, F: Fn(usize, &mut [f64]) -> Result<T> + Sync>(
    runs: usize,
    threads: usize,
    n: usize,
    f: F,
) -> Result<Vec<T>> {
    require(threads > 0 && runs > 0, "invalid worker or replicate count")?;
    thread::scope(|scope| {
        let mut jobs = vec![];
        let block = runs.div_ceil(threads);
        let f = &f;
        let work = move |start: usize| {
            let mut buf = vec![0.; n];
            (start..(start + block).min(runs))
                .map(|i| f(i, &mut buf))
                .collect::<Result<Vec<T>>>()
        };
        for start in (block..runs).step_by(block) {
            jobs.push(
                thread::Builder::new()
                    .spawn_scoped(scope, move || work(start))
                    .map_err(|_| "unable to start replicate worker")?,
            );
        }
        let mut out = Vec::with_capacity(runs);
        out.extend(work(0)?);
        for job in jobs {
            out.extend(job.join().map_err(|_| "replicate worker panicked")??);
        }
        Ok(out)
    })
}
fn combine(
    point: Vec<f64>,
    values: Vec<Vec<f64>>,
    scales: &[f64],
    center: Center,
    df: usize,
) -> Result<Estimate> {
    let p = point.len();
    require(
        p > 0 && finite(&point) && values.iter().all(|v| v.len() == p && finite(v)),
        "invalid replicate estimate",
    )?;
    let mut c = point.clone();
    if matches!(center, Center::Average) {
        c.fill(0.);
        for v in &values {
            for j in 0..p {
                c[j] += v[j] / values.len() as f64;
            }
        }
    }
    let mut covariance = vec![0.; p * p];
    for (mut v, &s) in values.into_iter().zip(scales) {
        for j in 0..p {
            v[j] -= c[j];
        }
        outer(&mut covariance, &v, &v, s);
    }
    require(finite(&covariance), "replicate overflow")?;
    Ok(Estimate {
        point,
        covariance,
        df,
    })
}
impl Replicates {
    pub fn len(&self) -> usize {
        self.scales.len()
    }
    pub fn is_empty(&self) -> bool {
        self.scales.is_empty()
    }
    pub fn estimate(
        &self,
        m: &impl Model,
        domain: Option<&[bool]>,
        threads: usize,
        center: Center,
    ) -> Result<Estimate> {
        let mut w = self.base.clone();
        mask(&mut w, domain)?;
        let point = m.fit(&w)?;
        let values = parallel(self.len(), threads, w.len(), |i, buf| {
            let factors = &self.factors[i];
            for ((t, &v), &u) in buf.iter_mut().zip(&w).zip(&self.index) {
                *t = v * factors.at(u, &self.strata);
            }
            mass(buf)?;
            m.fit(buf)
        })?;
        self.finish(point, values, center)
    }
}
pub(crate) fn mask(w: &mut [f64], domain: Option<&[bool]>) -> Result<()> {
    if let Some(d) = domain {
        require(w.len() == d.len(), "domain length mismatch")?;
        for (x, &keep) in w.iter_mut().zip(d) {
            if !keep {
                *x = 0.;
            }
        }
    }
    signed_mass(w)?;
    Ok(())
}
/// Supplied full replicate weights, stored replicate-major.
pub struct Supplied<'a> {
    pub base: &'a [f64],
    pub weights: &'a [f64],
    pub scales: &'a [f64],
    pub df: usize,
}
impl Supplied<'_> {
    pub fn estimate(
        &self,
        m: &impl Model,
        domain: Option<&[bool]>,
        threads: usize,
        center: Center,
    ) -> Result<Estimate> {
        let n = self.base.len();
        let r = self.scales.len();
        require(
            n.checked_mul(r) == Some(self.weights.len())
                && self.scales.iter().all(|s| s.is_finite() && *s >= 0.),
            "invalid supplied replicates",
        )?;
        mass(self.base)?;
        let mut w = self.base.to_vec();
        mask(&mut w, domain)?;
        let point = m.fit(&w)?;
        let values = parallel(
            r,
            threads,
            if domain.is_some() { n } else { 0 },
            |i, buf| {
                let row = &self.weights[i * n..][..n];
                signed_mass(row)?;
                if domain.is_some() {
                    buf.copy_from_slice(row);
                    mask(buf, domain)?;
                    m.fit(buf)
                } else {
                    m.fit(row)
                }
            },
        )?;
        combine(point, values, self.scales, center, self.df)
    }
}
/// Fused validation and accumulation. Independent lanes expose SIMD.
fn weighted(y: &[f64], w: &[f64]) -> Result<f64> {
    let mut s = [0.; 8];
    let mut t = [0.; 8];

    let (a, ar) = y.as_chunks::<8>();
    let (b, br) = w.as_chunks::<8>();
    for (x, v) in a.iter().zip(b) {
        for j in 0..8 {
            s[j] += v[j];
            t[j] += v[j] * x[j];
        }
    }
    for (&x, &v) in ar.iter().zip(br) {
        s[0] += v;
        t[0] += v * x;
    }
    let sum = s.iter().sum::<f64>();
    let mean = t.iter().sum::<f64>() / sum;
    require(
        sum > 0. && sum.is_finite() && mean.is_finite(),
        "invalid mean inputs",
    )?;
    Ok(mean)
}
/// Census successive difference replication with 4/R scaling.
pub fn sdr_mean(y: &[f64], base: &[f64], weights: &[f64], threads: usize) -> Result<Estimate> {
    let n = y.len();
    require(
        n > 0 && base.len() == n && weights.len().is_multiple_of(n),
        "invalid SDR dimensions",
    )?;
    let r = weights.len() / n;
    require(r > 0 && threads > 0, "invalid worker or replicate count")?;
    // Workers claim the next replicate when ready. Keep the reduction in
    // input order regardless of how work splits across heterogeneous cores.
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
    let values: Vec<_> = (0..r).map(|_| AtomicU64::new(0)).collect();
    let next = AtomicUsize::new(0);
    let work = || -> Result<()> {
        loop {
            let i = next.fetch_add(1, Relaxed);
            if i >= r {
                return Ok(());
            }
            let m = weighted(y, &weights[i * n..][..n])?;
            values[i].store(m.to_bits(), Relaxed);
        }
    };
    let point = thread::scope(|scope| -> Result<f64> {
        let mut jobs = Vec::with_capacity(threads.min(r + 1) - 1);
        for _ in 1..threads.min(r + 1) {
            jobs.push(
                thread::Builder::new()
                    .spawn_scoped(scope, work)
                    .map_err(|_| "unable to start SDR worker")?,
            );
        }
        require(base.iter().all(|&x| x >= 0.), "negative base weight")?;
        let point = weighted(y, base)?;
        work()?;
        for job in jobs {
            job.join().map_err(|_| "SDR worker panicked")??;
        }
        Ok(point)
    })?;
    let var = values
        .into_iter()
        .map(|v| (f64::from_bits(v.into_inner()) - point).powi(2))
        .sum::<f64>()
        * (4. / r as f64);
    require(var.is_finite(), "SDR overflow")?;
    Ok(Estimate {
        point: vec![point],
        covariance: vec![var],
        df: r,
    })
}
// Append one augmented row to an upper triangular QR factor by Givens rotations.
// The final column follows every rotation and stores Q'y.
fn insert(r: &mut [f64], row: &mut [f64], start: usize) {
    let width = row.len();
    for j in start..width - 1 {
        if row[j] == 0. {
            continue;
        }
        let dest = &mut r[j * width..][..width];
        let norm = dest[j].hypot(row[j]);
        let c = dest[j] / norm;
        let s = row[j] / norm;
        dest[j] = norm;
        for k in j + 1..width {
            let old = dest[k];
            dest[k] = c * old + s * row[k];
            row[k] = c * row[k] - s * old;
        }
    }
}
impl Factors {
    fn at(&self, u: usize, strata: &[usize]) -> f64 {
        match self {
            Self::Dense(a) => a[u],
            Self::Delete(drop, h, ratio) => {
                if *drop == u {
                    0.
                } else if strata[u] == *h {
                    *ratio
                } else {
                    1.
                }
            }
        }
    }
}
impl Replicates {
    /// Factor each weighted PSU once. Merge scaled triangular blocks for each refit.
    /// Best suited to many observations per PSU and modest regressor count.
    pub fn ols(
        &self,
        x: &[f64],
        y: &[f64],
        p: usize,
        domain: Option<&[bool]>,
        threads: usize,
        center: Center,
    ) -> Result<Estimate> {
        let mut w = self.base.clone();
        mask(&mut w, domain)?;
        matrix(x, w.len(), p)?;
        require(y.len() == w.len() && finite(y), "invalid outcome")?;
        let width = p + 1;
        let size = p * width;
        let mut blocks = vec![0.; size * self.strata.len()];
        let mut row = vec![0.; width];
        for (i, r) in x.chunks_exact(p).enumerate() {
            let off = self.index[i] * size;
            let scale = w[i].sqrt();
            for j in 0..p {
                row[j] = r[j] * scale;
            }
            row[p] = y[i] * scale;
            insert(&mut blocks[off..][..size], &mut row, 0);
        }
        let solve = |f: Option<&Factors>, buf: &mut [f64]| -> Result<Vec<f64>> {
            let (acc, tmp) = buf.split_at_mut(size);
            acc.fill(0.);
            for (u, block) in blocks.chunks_exact(size).enumerate() {
                let scale = f.map_or(1., |a| a.at(u, &self.strata).sqrt());
                if scale == 0. {
                    continue;
                }
                for (j, r) in block.chunks_exact(width).enumerate() {
                    for k in j..width {
                        tmp[k] = scale * r[k];
                    }
                    insert(acc, tmp, j);
                }
            }
            let mut b = vec![0.; p];
            let norm = acc
                .chunks_exact(width)
                .enumerate()
                .map(|(j, r)| r[j].abs())
                .fold(0., f64::max);
            for j in (0..p).rev() {
                let r = &acc[j * width..][..width];
                require(
                    r[j].abs() > norm * f64::EPSILON * p as f64,
                    "rank deficient QR",
                )?;
                b[j] = (r[p] - dot(&r[j + 1..p], &b[j + 1..])) / r[j];
            }
            Ok(b)
        };
        let point = solve(None, &mut vec![0.; size + width])?;
        let values = parallel(self.len(), threads, size + width, |i, buf| {
            solve(Some(&self.factors[i]), buf)
        })?;
        self.finish(point, values, center)
    }
}

impl Replicates {
    fn finish(
        &self,
        point: Vec<f64>,
        mut values: Vec<Vec<f64>>,
        center: Center,
    ) -> Result<Estimate> {
        if matches!(center, Center::Average) {
            if self.bootstrap {
                return combine(
                    point,
                    values,
                    &vec![1. / (self.len() - 1) as f64; self.len()],
                    center,
                    self.df,
                );
            }
            if matches!(self.factors.first(), Some(Factors::Delete(..))) {
                let p = point.len();
                require(
                    p > 0 && values.iter().all(|v| v.len() == p),
                    "invalid replicate dimension",
                )?;
                let mut start = 0;
                while start < values.len() {
                    let Factors::Delete(_, h, _) = self.factors[start] else {
                        unreachable!()
                    };
                    let mut end = start + 1;
                    while end < values.len()
                        && matches!(self.factors[end],Factors::Delete(_,k,_) if k==h)
                    {
                        end += 1;
                    }
                    let mut mean = vec![0.; p];
                    for v in &values[start..end] {
                        for j in 0..p {
                            mean[j] += v[j] / (end - start) as f64;
                        }
                    }
                    for v in &mut values[start..end] {
                        for j in 0..p {
                            v[j] -= mean[j];
                        }
                    }
                    start = end;
                }
                let mut result = combine(vec![0.; p], values, &self.scales, Center::Full, self.df)?;
                require(finite(&point), "nonfinite estimate")?;
                result.point = point;
                return Ok(result);
            }
        }
        combine(point, values, &self.scales, center, self.df)
    }
}
