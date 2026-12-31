use super::*;
#[derive(Clone, Copy)]
pub enum Distance {
    Linear,
    Entropy,
}
/// Independent columns of auxiliary variables and known population totals.
pub struct Calibration<'a> {
    pub x: &'a [f64],
    pub targets: &'a [f64],
    pub distance: Distance,
}
impl Calibration<'_> {
    fn evaluate(&self, w: &[f64], lambda: &[f64], out: &mut [f64]) -> (Vec<f64>, Vec<f64>, f64) {
        let p = lambda.len();
        let mut diff = self.targets.to_vec();
        let mut jac = vec![0.; p * p];
        for ((x, &v), t) in self.x.chunks_exact(p).zip(w).zip(out) {
            if v == 0. {
                *t = 0.;
                continue;
            }
            let a = dot(x, lambda);
            let d = match self.distance {
                Distance::Linear => {
                    *t = v * (1. + a);
                    v
                }
                Distance::Entropy => {
                    *t = v * a.exp();
                    *t
                }
            };
            outer(&mut jac, x, x, d);
            for j in 0..p {
                diff[j] -= *t * x[j];
            }
        }
        let err = diff
            .iter()
            .zip(self.targets)
            .map(|(a, b)| (a / (1. + b.abs())).powi(2))
            .sum::<f64>();
        (diff, jac, err)
    }
    pub fn weights(&self, w: &[f64]) -> Result<Vec<f64>> {
        mass(w)?;
        let p = self.targets.len();
        matrix(self.x, w.len(), p)?;
        require(finite(self.targets), "invalid controls")?;
        let mut lambda = vec![0.; p];
        let mut out = vec![0.; w.len()];
        for _ in 0..100 {
            let (diff, jac, err) = self.evaluate(w, &lambda, &mut out);
            if err <= 1e-20 {
                mass(&out)?;
                return Ok(out);
            }
            let step = matvec(&inverse(jac, p)?, &diff);
            let mut a = 1.;
            loop {
                let trial: Vec<_> = lambda.iter().zip(&step).map(|(b, d)| b + a * d).collect();
                if self.evaluate(w, &trial, &mut out).2 < err {
                    lambda = trial;
                    break;
                }
                a *= 0.5;
                require(a > 1e-14, "infeasible calibration")?;
            }
        }
        Err("calibration did not converge")
    }
    /// Differentiate the fitted calibration equations, including the full-sample controls.
    pub fn taylor(
        &self,
        design: &Design,
        m: &impl Model,
        domain: Option<&[bool]>,
    ) -> Result<Estimate> {
        let base = design.weights();
        let cal = self.weights(base)?;
        let mut w = cal.clone();
        mask(&mut w, domain)?;
        let point = m.fit(&w)?;
        let mut z = m.influence(&w, &point)?;
        let p = self.targets.len();
        let k = point.len();
        require(
            k > 0 && z.len() == k * w.len() && finite(&point),
            "invalid model output",
        )?;
        let mut jac = vec![0.; p * p];
        let mut cross = vec![0.; k * p];
        for (i, x) in self.x.chunks_exact(p).enumerate() {
            let d = match self.distance {
                Distance::Linear => base[i],
                Distance::Entropy => cal[i],
            };
            outer(&mut jac, x, x, d);
            if w[i] > 0. {
                outer(&mut cross, &z[i * k..][..k], x, d / w[i]);
            } else {
                z[i * k..][..k].fill(0.);
            }
        }
        let inv = inverse(jac, p)?;
        for r in cross.chunks_exact_mut(p) {
            r.copy_from_slice(&matvec(&inv, r));
        }
        for (i, x) in self.x.chunks_exact(p).enumerate() {
            for (v, b) in z[i * k..][..k].iter_mut().zip(cross.chunks_exact(p)) {
                *v -= cal[i] * dot(b, x);
            }
        }
        Ok(Estimate {
            point,
            covariance: design.variance(&z, k)?,
            df: design.df(),
        })
    }
}
/// Refit calibration inside each replicate. Apply any domain here, after calibration.
pub struct Calibrated<'a, M> {
    pub controls: Calibration<'a>,
    pub model: M,
    pub domain: Option<&'a [bool]>,
}
impl<M: Model> Model for Calibrated<'_, M> {
    fn fit(&self, w: &[f64]) -> Result<Vec<f64>> {
        let mut a = self.controls.weights(w)?;
        mask(&mut a, self.domain)?;
        self.model.fit(&a)
    }
    fn influence(&self, _: &[f64], _: &[f64]) -> Result<Vec<f64>> {
        Err("use Calibration::taylor with the original design")
    }
}
pub fn poststratify(w: &[f64], cells: &[usize], targets: &[f64]) -> Result<Vec<f64>> {
    mass(w)?;
    require(
        w.len() == cells.len() && finite(targets) && targets.iter().all(|&x| x >= 0.),
        "invalid poststrata",
    )?;
    let mut s = vec![0.; targets.len()];
    for (&c, &v) in cells.iter().zip(w) {
        *s.get_mut(c).ok_or("invalid cell")? += v;
    }
    for (a, &t) in s.iter_mut().zip(targets) {
        require(*a > 0. || t == 0., "empty poststratum")?;
        if *a > 0. {
            *a = t / *a;
        }
    }
    let out: Vec<_> = cells.iter().zip(w).map(|(&c, v)| s[c] * v).collect();
    mass(&out)?;
    Ok(out)
}
