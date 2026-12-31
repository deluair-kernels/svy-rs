//! Design-based inference. Dense matrices are row-major throughout.
#![forbid(unsafe_code)]
mod calibration;
mod design;
mod inference;
mod models;
mod paired;
mod replicate;
pub use calibration::*;
pub use design::*;
pub use inference::*;
pub use models::*;
pub use paired::*;
pub use replicate::*;
pub type Result<T> = std::result::Result<T, &'static str>;
pub(crate) fn require(ok: bool, msg: &'static str) -> Result<()> {
    if ok { Ok(()) } else { Err(msg) }
}
fn finite(x: &[f64]) -> bool {
    x.iter().all(|v| v.is_finite())
}
fn mass(w: &[f64]) -> Result<f64> {
    let s = w.iter().sum::<f64>();
    require(
        s.is_finite() && s > 0. && w.iter().all(|v| *v >= 0.),
        "invalid weights or empty domain",
    )?;
    Ok(s)
}
#[derive(Debug, Clone)]
pub struct Estimate {
    pub point: Vec<f64>,
    pub covariance: Vec<f64>,
    pub df: usize,
}
impl Estimate {
    pub fn se(&self) -> Vec<f64> {
        (0..self.point.len())
            .map(|i| self.covariance[i * (self.point.len() + 1)].sqrt())
            .collect()
    }
}
fn outer(a: &mut [f64], x: &[f64], y: &[f64], scale: f64) {
    for (r, &u) in a.chunks_exact_mut(y.len()).zip(x) {
        for (v, &t) in r.iter_mut().zip(y) {
            *v += scale * u * t;
        }
    }
}
fn matvec(a: &[f64], x: &[f64]) -> Vec<f64> {
    a.chunks_exact(x.len()).map(|r| dot(r, x)).collect()
}
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(u, v)| u * v).sum()
}
// Scaled partial pivoting. Reuse the inverse for all observation scores.
fn inverse(mut a: Vec<f64>, p: usize) -> Result<Vec<f64>> {
    let mut b = vec![0.; p * p];
    for i in 0..p {
        let s = a[i * p..(i + 1) * p]
            .iter()
            .fold(0_f64, |s, t| s.max(t.abs()));
        require(s > 0. && s.is_finite(), "singular system")?;
        for j in 0..p {
            a[i * p + j] /= s;
        }
        b[i * p + i] = 1. / s;
    }
    for k in 0..p {
        let i = (k..p)
            .max_by(|i, j| a[i * p + k].abs().total_cmp(&a[j * p + k].abs()))
            .unwrap();
        for j in 0..p {
            a.swap(i * p + j, k * p + j);
            b.swap(i * p + j, k * p + j);
        }
        let d = a[k * p + k];
        require(
            d.abs() > 64. * f64::EPSILON * p as f64,
            "singular or ill-conditioned system",
        )?;
        for j in 0..p {
            a[k * p + j] /= d;
            b[k * p + j] /= d;
        }
        for i in 0..p {
            if i != k {
                let f = a[i * p + k];
                for j in 0..p {
                    a[i * p + j] -= f * a[k * p + j];
                    b[i * p + j] -= f * b[k * p + j];
                }
            }
        }
    }
    require(finite(&b), "inverse overflow")?;
    Ok(b)
}
fn signed_mass(w: &[f64]) -> Result<f64> {
    let s = w.iter().sum::<f64>();
    require(s.is_finite() && s > 0., "invalid replicate mass")?;
    Ok(s)
}
