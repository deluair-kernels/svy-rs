use super::*;
#[derive(Debug)]
pub struct Effects {
    pub deff: f64,
    pub deft: f64,
}
/// SRS without replacement for DEFF, with replacement for DEFT.
pub fn effects(variance: f64, srs_wr: f64, fraction: f64) -> Result<Effects> {
    require(
        variance >= 0.
            && variance.is_finite()
            && srs_wr > 0.
            && srs_wr.is_finite()
            && (0. ..1.).contains(&fraction),
        "invalid SRS comparison",
    )?;
    Ok(Effects {
        deff: variance / (srs_wr * (1. - fraction)),
        deft: (variance / srs_wr).sqrt(),
    })
}
#[derive(Debug)]
pub struct FTest {
    pub f: f64,
    pub numerator: f64,
    pub denominator: f64,
    pub p_value: f64,
}
/// Second-order Rao-Scott correction of an SRS quadratic form.
pub fn rao_scott(diff: &[f64], design: &[f64], srs: &[f64], df: usize) -> Result<FTest> {
    let p = diff.len();
    matrix(design, p, p)?;
    matrix(srs, p, p)?;
    require(
        df > 0 && finite(diff),
        "invalid test degrees of freedom or contrasts",
    )?;
    let inv = inverse(srs.to_vec(), p)?;
    let q = dot(diff, &matvec(&inv, diff));
    let mut d = vec![0.; p * p];
    for (r, x) in d.chunks_exact_mut(p).zip(inv.chunks_exact(p)) {
        r.copy_from_slice(&matvec(design, x));
    }
    let mut tr = 0.;
    let mut sq = 0.;
    for i in 0..p {
        tr += d[i * p + i];
        for j in 0..p {
            sq += d[i * p + j] * d[j * p + i];
        }
    }
    require(tr > 0. && sq > 0. && q >= 0., "degenerate covariance")?;
    let f = q / tr;
    let numerator = tr * tr / sq;
    let denominator = numerator * df as f64;
    let p_value = beta(
        denominator / 2.,
        numerator / 2.,
        denominator / (denominator + numerator * f),
    )?;
    Ok(FTest {
        f,
        numerator,
        denominator,
        p_value,
    })
}
/// Weighted independence test. Categories are dense, zero-based integers.
pub fn independence(
    d: &Design,
    row: &[usize],
    col: &[usize],
    domain: Option<&[bool]>,
) -> Result<FTest> {
    let w = d.domain(domain)?;
    let n = w.len();
    require(row.len() == n && col.len() == n, "table length mismatch")?;
    let a = *row.iter().max().unwrap();
    let b = *col.iter().max().unwrap();
    require(a > 0 && b > 0 && a < n && b < n, "invalid categories")?;
    let p = a * b;
    let mut r = vec![0.; a + 1];
    let mut c = vec![0.; b + 1];
    let mut diff = vec![0.; p];
    let sum = mass(&w)?;
    for i in 0..n {
        let v = w[i] / sum;
        r[row[i]] += v;
        c[col[i]] += v;
        if row[i] < a && col[i] < b {
            diff[row[i] * b + col[i]] += v;
        }
    }
    require(r.iter().chain(&c).all(|&x| x > 0.), "empty margin")?;
    let count = w.iter().filter(|&&v| v > 0.).count() as f64;
    let mut srs = vec![0.; p * p];
    let mut z = vec![0.; n * p];
    for j in 0..p {
        let (u, v) = (j / b, j % b);
        diff[j] -= r[u] * c[v];
        for k in 0..p {
            srs[j * p + k] = r[u]
                * (f64::from(u == k / b) - r[k / b])
                * c[v]
                * (f64::from(v == k % b) - c[k % b])
                / count;
        }
        for i in 0..n {
            z[i * p + j] = w[i] / sum
                * ((f64::from(row[i] == u) - r[u]) * (f64::from(col[i] == v) - c[v]) - diff[j]);
        }
    }
    rao_scott(&diff, &d.variance(&z, p)?, &srs, d.df())
}
// Log gamma by recurrence to the Stirling expansion.
fn lg(mut x: f64) -> f64 {
    let mut s = 0.;
    while x < 12. {
        s -= x.ln();
        x += 1.;
    }
    let t = 1. / (x * x);
    s + (x - 0.5) * x.ln() - x
        + 0.5 * (2. * std::f64::consts::PI).ln()
        + (1. / 12. + t * (-1. / 360. + t * (1. / 1260. + t * (-1. / 1680. + t / 1188.)))) / x
}
fn beta(a: f64, b: f64, x: f64) -> Result<f64> {
    require(
        a > 0. && b > 0. && a.is_finite() && b.is_finite() && (0. ..=1.).contains(&x),
        "invalid beta arguments",
    )?;
    if x == 0. || x == 1. {
        return Ok(x);
    }
    if x > (a + 1.) / (a + b + 2.) {
        return Ok(1. - beta_cf(b, a, 1. - x)?);
    }
    beta_cf(a, b, x)
}
fn beta_cf(a: f64, b: f64, x: f64) -> Result<f64> {
    let front = (lg(a + b) - lg(a) - lg(b) + a * x.ln() + b * (-x).ln_1p()).exp() / a;
    let safe = |v: f64| if v.abs() < 1e-290 { 1e-290 } else { v };
    let mut c = 1.;
    let mut d = 1. / safe(1. - (a + b) * x / (a + 1.));
    let mut h = d;
    for i in 1..=10000 {
        let m = i as f64;
        let t = a + 2. * m;
        for (j, k) in [
            m * (b - m) * x / ((t - 1.) * t),
            -(a + m) * (a + b + m) * x / (t * (t + 1.)),
        ]
        .into_iter()
        .enumerate()
        {
            d = 1. / safe(1. + k * d);
            c = safe(1. + k / c);
            h *= d * c;
            if j == 1 && (d * c - 1.).abs() < 4e-15 {
                return Ok((front * h).clamp(0., 1.));
            }
        }
    }
    Err("beta continued fraction failed")
}
impl Design {
    /// SRS-with-replacement covariance under the weighted empirical population.
    /// Uses all positive-weight sample rows, with zero scores outside the domain.
    pub fn srs_wr(&self, m: &impl Model, domain: Option<&[bool]>) -> Result<Vec<f64>> {
        let w = self.domain(domain)?;
        let b = m.fit(&w)?;
        let p = b.len();
        let z = m.influence(&w, &b)?;
        require(
            p > 0 && finite(&b) && z.len() == p * w.len(),
            "invalid scores",
        )?;
        let n = self.weights().iter().filter(|&&v| v > 0.).count();
        require(n > 1, "SRS needs two observations")?;
        let total = mass(self.weights())?;
        let mut mean = vec![0.; p];
        for (r, &v) in z.chunks_exact(p).zip(&w) {
            if v > 0. {
                for j in 0..p {
                    mean[j] += r[j] / total;
                }
            }
        }
        let mut out = vec![0.; p * p];
        let mut tmp = vec![0.; p];
        for ((r, &v), &base) in z.chunks_exact(p).zip(&w).zip(self.weights()) {
            if base == 0. {
                continue;
            }
            for j in 0..p {
                tmp[j] = if v > 0. { r[j] / base } else { 0. } - mean[j];
            }
            outer(&mut out, &tmp, &tmp, base * total / (n - 1) as f64);
        }
        require(finite(&out), "nonfinite SRS variance")?;
        Ok(out)
    }
}
impl Estimate {
    /// Componentwise ratios against a full SRS-WR covariance matrix.
    pub fn design_effects(&self, srs: &[f64], fraction: f64) -> Result<Vec<Effects>> {
        let p = self.point.len();
        matrix(srs, p, p)?;
        matrix(&self.covariance, p, p)?;
        (0..p)
            .map(|i| {
                let k = i * (p + 1);
                effects(self.covariance[k], srs[k], fraction)
            })
            .collect()
    }
    /// Test L beta = null. Each row of L is a contrast.
    pub fn test(&self, l: &[f64], null: &[f64], srs: &[f64]) -> Result<FTest> {
        let p = self.point.len();
        let q = null.len();
        matrix(l, q, p)?;
        matrix(srs, p, p)?;
        matrix(&self.covariance, p, p)?;
        let mut diff = matvec(l, &self.point);
        for (v, t) in diff.iter_mut().zip(null) {
            *v -= t;
        }
        let transform = |a: &[f64]| {
            let mut out = Vec::with_capacity(q * q);
            for r in l.chunks_exact(p) {
                let tmp = matvec(a, r);
                out.extend(matvec(l, &tmp));
            }
            out
        };
        rao_scott(
            &diff,
            &transform(&self.covariance),
            &transform(srs),
            self.df,
        )
    }
}
