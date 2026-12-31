use super::*;
/// Influence rows include the weight and inverse estimating-equation derivative.
pub trait Model: Sync {
    fn fit(&self, w: &[f64]) -> Result<Vec<f64>>;
    fn influence(&self, w: &[f64], point: &[f64]) -> Result<Vec<f64>>;
}
pub struct Mean<'a>(pub &'a [f64]);
pub struct Total<'a>(pub &'a [f64]);
fn check(y: &[f64], w: &[f64]) -> Result<f64> {
    require(y.len() == w.len() && finite(y), "invalid outcome")?;
    signed_mass(w)
}
impl Model for Mean<'_> {
    fn fit(&self, w: &[f64]) -> Result<Vec<f64>> {
        let s = check(self.0, w)?;
        Ok(vec![dot(self.0, w) / s])
    }
    fn influence(&self, w: &[f64], b: &[f64]) -> Result<Vec<f64>> {
        let s = check(self.0, w)?;
        require(b.len() == 1, "mean dimension")?;
        Ok(w.iter()
            .zip(self.0)
            .map(|(v, y)| v * (y - b[0]) / s)
            .collect())
    }
}
impl Model for Total<'_> {
    fn fit(&self, w: &[f64]) -> Result<Vec<f64>> {
        check(self.0, w)?;
        Ok(vec![dot(self.0, w)])
    }
    fn influence(&self, w: &[f64], _: &[f64]) -> Result<Vec<f64>> {
        check(self.0, w)?;
        Ok(w.iter().zip(self.0).map(|(v, y)| v * y).collect())
    }
}
/// Ratio of weighted totals, linearized at the fitted ratio.
pub struct Ratio<'a> {
    pub numerator: &'a [f64],
    pub denominator: &'a [f64],
}
impl Ratio<'_> {
    fn divisor(&self, w: &[f64]) -> Result<f64> {
        check(self.numerator, w)?;
        require(
            self.denominator.len() == w.len() && finite(self.denominator),
            "invalid denominator",
        )?;
        let total = dot(self.denominator, w);
        require(
            total.is_finite() && total != 0.,
            "invalid denominator total",
        )?;
        Ok(total)
    }
}
impl Model for Ratio<'_> {
    fn fit(&self, w: &[f64]) -> Result<Vec<f64>> {
        let total = self.divisor(w)?;
        let ratio = dot(self.numerator, w) / total;
        require(ratio.is_finite(), "ratio overflow")?;
        Ok(vec![ratio])
    }
    fn influence(&self, w: &[f64], b: &[f64]) -> Result<Vec<f64>> {
        require(b.len() == 1, "ratio dimension")?;
        let total = self.divisor(w)?;
        Ok(w.iter()
            .zip(self.numerator)
            .zip(self.denominator)
            .map(|((&v, &y), &x)| v * (y - b[0] * x) / total)
            .collect())
    }
}
pub struct Quantile<'a> {
    pub y: &'a [f64],
    pub tau: f64,
    pub bandwidth: f64,
}
impl Model for Quantile<'_> {
    fn fit(&self, w: &[f64]) -> Result<Vec<f64>> {
        mass(w)?;
        let target = check(self.y, w)? * self.tau;
        require(self.tau > 0. && self.tau < 1., "invalid quantile")?;
        let mut order: Vec<_> = (0..w.len()).filter(|&i| w[i] > 0.).collect();
        order.sort_unstable_by(|&i, &j| self.y[i].total_cmp(&self.y[j]));
        let mut sum = 0.;
        for &i in &order {
            sum += w[i];
            if sum >= target {
                return Ok(vec![self.y[i]]);
            }
        }
        Ok(vec![self.y[*order.last().unwrap()]])
    }
    fn influence(&self, w: &[f64], b: &[f64]) -> Result<Vec<f64>> {
        check(self.y, w)?;
        let h = self.bandwidth;
        require(
            b.len() == 1 && h.is_finite() && h > 0.,
            "invalid quantile bandwidth or dimension",
        )?;
        let density: f64 = self
            .y
            .iter()
            .zip(w)
            .map(|(y, v)| v * (-0.5 * ((y - b[0]) / h).powi(2)).exp())
            .sum::<f64>()
            / (h * (2. * std::f64::consts::PI).sqrt());
        require(density > 0., "zero density")?;
        Ok(self
            .y
            .iter()
            .zip(w)
            .map(|(&y, v)| v * (self.tau - f64::from(y <= b[0])) / density)
            .collect())
    }
}
#[derive(Clone, Copy, PartialEq)]
pub enum Family {
    Gaussian,
    Binomial,
    Poisson,
}
/// Weighted least squares, binary logistic choice or log-link Poisson.
pub struct Glm<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub p: usize,
    pub family: Family,
}
pub(crate) fn matrix(x: &[f64], n: usize, p: usize) -> Result<()> {
    require(
        p > 0 && n.checked_mul(p) == Some(x.len()) && finite(x),
        "invalid matrix",
    )
}
fn moments(f: Family, t: f64) -> (f64, f64) {
    match f {
        Family::Gaussian => (t, 1.),
        Family::Poisson => (t.exp(), t.exp()),
        Family::Binomial => {
            let a = (-t.abs()).exp();
            (
                if t >= 0. { 1. / (1. + a) } else { a / (1. + a) },
                a / (1. + a).powi(2),
            )
        }
    }
}
impl Glm<'_> {
    fn validate(&self, w: &[f64]) -> Result<()> {
        check(self.y, w)?;
        matrix(self.x, w.len(), self.p)?;
        require(
            self.y.iter().all(|&y| match self.family {
                Family::Gaussian => true,
                Family::Binomial => (0. ..=1.).contains(&y),
                Family::Poisson => y >= 0.,
            }),
            "outcome outside family support",
        )
    }
    fn system(&self, w: &[f64], b: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
        let p = self.p;
        let mut info = vec![0.; p * p];
        let mut score = vec![0.; p];
        for ((x, &v), y) in self.x.chunks_exact(p).zip(w).zip(self.y) {
            if v == 0. {
                continue;
            }
            let (mu, var) = moments(self.family, dot(x, b));
            outer(&mut info, x, x, v * var);
            for j in 0..p {
                score[j] += x[j] * v * (y - mu);
            }
        }
        Ok((inverse(info, p)?, score))
    }
    fn loss(&self, w: &[f64], b: &[f64]) -> f64 {
        self.x
            .chunks_exact(self.p)
            .zip(w)
            .zip(self.y)
            .filter(|&((_, v), _)| *v != 0.)
            .map(|((x, v), y)| {
                let t = dot(x, b);
                v * (match self.family {
                    Family::Binomial => t.max(0.) + (-t.abs()).exp().ln_1p(),
                    Family::Poisson => t.exp(),
                    Family::Gaussian => 0.5 * t * t,
                } - y * t)
            })
            .sum()
    }
}
impl Model for Glm<'_> {
    fn fit(&self, w: &[f64]) -> Result<Vec<f64>> {
        self.validate(w)?;
        let mut b = vec![0.; self.p];
        for _ in 0..100 {
            let (bread, s) = self.system(w, &b)?;
            let step = matvec(&bread, &s);
            require(finite(&step), "nonfinite Newton step")?;
            if self.family == Family::Gaussian {
                return Ok(step);
            }
            let old = self.loss(w, &b);
            let mut a = 1.;
            let mut trial = b.clone();
            loop {
                for j in 0..self.p {
                    trial[j] = b[j] + a * step[j];
                }
                let loss = self.loss(w, &trial);
                if loss.is_finite() && loss <= old + 1e-14 * (1. + old.abs()) {
                    break;
                }
                a *= 0.5;
                require(a > 1e-12, "GLM line search failed")?;
            }
            if step
                .iter()
                .zip(&b)
                .all(|(d, t)| d.abs() < 1e-10 * (1. + t.abs()))
            {
                return Ok(trial);
            }
            b = trial;
        }
        Err("GLM failed to converge")
    }
    fn influence(&self, w: &[f64], b: &[f64]) -> Result<Vec<f64>> {
        self.validate(w)?;
        require(b.len() == self.p, "coefficient dimension")?;
        let (bread, _) = self.system(w, b)?;
        Ok(scores(self.x, self.x, self.y, w, b, &bread, self.family))
    }
}
fn scores(
    x: &[f64],
    instruments: &[f64],
    y: &[f64],
    w: &[f64],
    b: &[f64],
    bread: &[f64],
    family: Family,
) -> Vec<f64> {
    let p = b.len();
    let mut out = vec![0.; x.len()];
    for (i, row) in out.chunks_exact_mut(p).enumerate() {
        if w[i] == 0. {
            continue;
        }
        let e = w[i] * (y[i] - moments(family, dot(&x[i * p..][..p], b)).0);
        for (v, r) in row.iter_mut().zip(bread.chunks_exact(p)) {
            *v = e * dot(r, &instruments[i * p..][..p]);
        }
    }
    out
}
/// Weighted two-stage least squares. Z must include exogenous regressors.
pub struct Iv<'a> {
    pub x: &'a [f64],
    pub y: &'a [f64],
    pub z: &'a [f64],
    pub p: usize,
    pub q: usize,
}
struct Projection {
    fitted: Vec<f64>,
    bread: Vec<f64>,
    z_inv: Vec<f64>,
}
impl Iv<'_> {
    fn project(&self, w: &[f64]) -> Result<Projection> {
        let (p, q) = (self.p, self.q);
        check(self.y, w)?;
        matrix(self.x, w.len(), p)?;
        matrix(self.z, w.len(), q)?;
        require(q >= p, "underidentified IV")?;
        let mut zz = vec![0.; q * q];
        let mut xz = vec![0.; p * q];
        for ((x, z), &v) in self.x.chunks_exact(p).zip(self.z.chunks_exact(q)).zip(w) {
            outer(&mut zz, z, z, v);
            outer(&mut xz, x, z, v);
        }
        let inv = inverse(zz, q)?;
        let mut proj = vec![];
        for r in xz.chunks_exact(q) {
            proj.extend(matvec(&inv, r));
        }
        let mut fitted = vec![0.; self.x.len()];
        let mut info = vec![0.; p * p];
        for ((r, z), &v) in fitted
            .chunks_exact_mut(p)
            .zip(self.z.chunks_exact(q))
            .zip(w)
        {
            for (t, k) in r.iter_mut().zip(proj.chunks_exact(q)) {
                *t = dot(z, k);
            }
            outer(&mut info, r, r, v);
        }
        Ok(Projection {
            fitted,
            bread: inverse(info, p)?,
            z_inv: inv,
        })
    }
}
impl Model for Iv<'_> {
    fn fit(&self, w: &[f64]) -> Result<Vec<f64>> {
        let Projection {
            fitted: f,
            bread: inv,
            ..
        } = self.project(w)?;
        let mut s = vec![0.; self.p];
        for ((r, v), y) in f.chunks_exact(self.p).zip(w).zip(self.y) {
            for j in 0..self.p {
                s[j] += r[j] * v * y;
            }
        }
        Ok(matvec(&inv, &s))
    }
    fn influence(&self, w: &[f64], b: &[f64]) -> Result<Vec<f64>> {
        require(b.len() == self.p, "coefficient dimension")?;
        let Projection {
            fitted,
            bread,
            z_inv,
        } = self.project(w)?;
        let mut out = scores(self.x, &fitted, self.y, w, b, &bread, Family::Gaussian);
        // Overidentification leaves a projected structural residual. Differentiate
        // the first-stage projection too, including the inverse Z'WZ term.
        if self.q > self.p {
            let mut ze = vec![0.; self.q];
            for (i, z) in self.z.chunks_exact(self.q).enumerate() {
                let e = w[i] * (self.y[i] - dot(&self.x[i * self.p..][..self.p], b));
                for j in 0..self.q {
                    ze[j] += z[j] * e;
                }
            }
            let gamma = matvec(&z_inv, &ze);
            let mut residual = vec![0.; self.p];
            for (i, z) in self.z.chunks_exact(self.q).enumerate() {
                let off = i * self.p;
                for j in 0..self.p {
                    residual[j] = self.x[off + j] - fitted[off + j];
                }
                let v = w[i] * dot(z, &gamma);
                for (j, r) in bread.chunks_exact(self.p).enumerate() {
                    out[off + j] += v * dot(r, &residual);
                }
            }
        }
        Ok(out)
    }
}
/// Baseline-category multinomial logit. Class zero is the reference.
/// Parameters are contiguous by class, starting with class one.
pub struct Multinomial<'a> {
    pub x: &'a [f64],
    pub choice: &'a [usize],
    pub p: usize,
    pub classes: usize,
}
impl Multinomial<'_> {
    fn size(&self, w: &[f64]) -> Result<usize> {
        signed_mass(w)?;
        matrix(self.x, w.len(), self.p)?;
        require(
            self.classes >= 2
                && self.classes <= w.len()
                && self.choice.len() == w.len()
                && self.choice.iter().all(|&c| c < self.classes),
            "invalid choices",
        )?;
        let k = self.p * (self.classes - 1);
        require(k.checked_mul(k).is_some(), "choice dimension overflow")?;
        Ok(k)
    }
    fn evaluate(
        &self,
        w: &[f64],
        b: &[f64],
        mut info: Option<&mut [f64]>,
        mut score: Option<&mut [f64]>,
        mut rows: Option<&mut [f64]>,
    ) -> f64 {
        let k = b.len();
        let mut prob = vec![0.; self.classes];
        let mut loss = 0.;
        for (i, x) in self.x.chunks_exact(self.p).enumerate() {
            if w[i] == 0. {
                continue;
            }
            prob[0] = 0.;
            for (a, r) in b.chunks_exact(self.p).enumerate() {
                prob[a + 1] = dot(r, x);
            }
            let top = prob.iter().copied().fold(0., f64::max);
            let offset = top - prob[self.choice[i]];
            let mut sum = 0.;
            for t in &mut prob {
                *t = (*t - top).exp();
                sum += *t;
            }
            loss += w[i] * (offset + sum.ln());
            if info.is_none() {
                continue;
            }
            for t in &mut prob {
                *t /= sum;
            }
            for a in 1..self.classes {
                let e = w[i] * (f64::from(self.choice[i] == a) - prob[a]);
                for (j, &val) in x.iter().enumerate() {
                    let u = (a - 1) * self.p + j;
                    if let Some(s) = score.as_deref_mut() {
                        s[u] += e * val;
                    }
                    if let Some(r) = rows.as_deref_mut() {
                        r[i * k + u] = e * val;
                    }
                    if let Some(h) = info.as_deref_mut() {
                        for c in 1..self.classes {
                            let factor = w[i] * prob[a] * (f64::from(a == c) - prob[c]) * val;
                            let start = u * k + (c - 1) * self.p;
                            for l in 0..self.p {
                                h[start + l] += factor * x[l];
                            }
                        }
                    }
                }
            }
        }
        loss
    }
}
impl Model for Multinomial<'_> {
    fn fit(&self, w: &[f64]) -> Result<Vec<f64>> {
        let k = self.size(w)?;
        let mut b = vec![0.; k];
        let mut trial = b.clone();
        let mut h = vec![0.; k * k];
        let mut s = vec![0.; k];
        for _ in 0..100 {
            h.fill(0.);
            s.fill(0.);
            let old = self.evaluate(w, &b, Some(&mut h), Some(&mut s), None);
            let step = matvec(&inverse(h.clone(), k)?, &s);
            let mut a = 1.;
            loop {
                for j in 0..k {
                    trial[j] = b[j] + a * step[j];
                }
                let loss = self.evaluate(w, &trial, None, None, None);
                if loss.is_finite() && loss <= old + 1e-14 * (1. + old.abs()) {
                    break;
                }
                a *= 0.5;
                require(a > 1e-12, "choice line search failed")?;
            }
            if step.iter().all(|d| d.abs() < 1e-10) {
                return Ok(trial);
            }
            std::mem::swap(&mut b, &mut trial);
        }
        Err("choice model failed to converge")
    }
    fn influence(&self, w: &[f64], b: &[f64]) -> Result<Vec<f64>> {
        let k = self.size(w)?;
        require(k == b.len(), "choice dimension mismatch")?;
        let mut h = vec![0.; k * k];
        let mut z = vec![0.; k * w.len()];
        self.evaluate(w, b, Some(&mut h), None, Some(&mut z));
        let inv = inverse(h, k)?;
        let mut tmp = vec![0.; k];
        for r in z.chunks_exact_mut(k) {
            tmp.copy_from_slice(r);
            for (v, row) in r.iter_mut().zip(inv.chunks_exact(k)) {
                *v = dot(row, &tmp);
            }
        }
        Ok(z)
    }
}
