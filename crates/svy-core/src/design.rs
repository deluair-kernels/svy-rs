use super::*;
use std::collections::HashMap;
#[derive(Clone, Copy, Debug)]
pub enum Lonely {
    Error,
    Certainty,
    Centered,
    Scaled,
}
/// Supply a constant sampling fraction per stratum within parent. None means WR.
pub struct Stage<'a> {
    pub strata: &'a [u64],
    pub units: &'a [u64],
    pub fractions: Option<&'a [f64]>,
}
pub(crate) struct Group {
    pub ids: Vec<usize>,
    pub f: f64,
    pub parent: usize,
    pub scale: f64,
}
pub(crate) struct Level {
    pub groups: Vec<Group>,
    pub index: Vec<usize>,
    pub count: usize,
}
pub struct Design {
    pub(crate) levels: Vec<Level>,
    pub(crate) w: Vec<f64>,
    lonely: Lonely,
    df: usize,
}
impl Design {
    pub fn new(w: &[f64], stages: &[Stage], lonely: Lonely) -> Result<Self> {
        mass(w)?;
        require(!stages.is_empty(), "missing design stage")?;
        let n = w.len();
        let mut levels = vec![];
        let mut parent = vec![0; n];
        let mut factors = vec![1.];
        for s in stages {
            require(
                s.strata.len() == n
                    && s.units.len() == n
                    && s.fractions.is_none_or(|f| f.len() == n),
                "stage length mismatch",
            )?;
            let mut groups = Vec::new();
            let mut strata = HashMap::new();
            let mut units = HashMap::new();
            let mut index = Vec::with_capacity(n);
            let mut next = vec![];
            for (i, &par) in parent.iter().enumerate() {
                let f = s.fractions.map_or(0., |a| a[i]);
                require((0. ..=1.).contains(&f), "invalid sampling fraction")?;
                let h = *strata.entry((par, s.strata[i])).or_insert_with(|| {
                    groups.push(Group {
                        ids: vec![],
                        f,
                        parent: par,
                        scale: factors[par],
                    });
                    groups.len() - 1
                });
                require(groups[h].f == f, "FPC varies within stratum")?;
                index.push(*units.entry((h, s.units[i])).or_insert_with(|| {
                    let id = next.len();
                    groups[h].ids.push(id);
                    next.push(f * factors[par]);
                    id
                }));
            }
            parent = index.clone();
            factors = next;
            levels.push(Level {
                groups,
                index,
                count: factors.len(),
            });
        }
        let df = levels[0].count - levels[0].groups.len();
        Ok(Self {
            levels,
            w: w.to_vec(),
            lonely,
            df,
        })
    }
    pub fn df(&self) -> usize {
        self.df
    }
    pub fn weights(&self) -> &[f64] {
        &self.w
    }
    pub(crate) fn domain(&self, d: Option<&[bool]>) -> Result<Vec<f64>> {
        let mut w = self.w.clone();
        if let Some(d) = d {
            require(d.len() == w.len(), "domain length mismatch")?;
            for (v, &keep) in w.iter_mut().zip(d) {
                if !keep {
                    *v = 0.;
                }
            }
        }
        mass(&w)?;
        Ok(w)
    }
    pub fn taylor(&self, m: &impl Model, d: Option<&[bool]>) -> Result<Estimate> {
        let w = self.domain(d)?;
        let point = m.fit(&w)?;
        let mut z = m.influence(&w, &point)?;
        let p = point.len();
        require(
            p > 0 && finite(&point) && z.len() == p * w.len(),
            "invalid model output",
        )?;
        for (row, &v) in z.chunks_exact_mut(p).zip(&w) {
            if v == 0. {
                row.fill(0.);
            }
        }
        let covariance = self.variance(&z, p)?;
        Ok(Estimate {
            point,
            covariance,
            df: self.df,
        })
    }
    /// Variance of row-major, already weighted linearized variables.
    pub fn variance(&self, z: &[f64], p: usize) -> Result<Vec<f64>> {
        require(
            p > 0
                && z.len().checked_div(p) == Some(self.w.len())
                && z.len().is_multiple_of(p)
                && finite(z),
            "invalid influences",
        )?;
        let mut cov = vec![0.; p * p];
        let mut delta = vec![0.; p];
        let mut parents = 1;
        for l in &self.levels {
            let mut sums = vec![0.; p * l.count];
            let mut grand = vec![0.; p * parents];
            let mut counts = vec![0; parents];
            let mut multi = vec![0; parents];
            let mut single = vec![0; parents];
            for (&u, row) in l.index.iter().zip(z.chunks_exact(p)) {
                for j in 0..p {
                    sums[u * p + j] += row[j];
                }
            }
            for g in &l.groups {
                let k = g.parent;
                counts[k] += g.ids.len();
                if g.ids.len() > 1 {
                    multi[k] += 1;
                } else if g.f < 1. {
                    single[k] += 1;
                }
                for &u in &g.ids {
                    for j in 0..p {
                        grand[k * p + j] += sums[u * p + j];
                    }
                }
            }
            let mut mean = vec![0.; p];
            for g in &l.groups {
                let n = g.ids.len();
                let k = g.parent;
                let mut scale = g.scale * (1. - g.f);
                if scale == 0. {
                    continue;
                }
                if n == 1 {
                    match self.lonely {
                        Lonely::Error => return Err("lonely PSU"),
                        Lonely::Certainty => continue,
                        Lonely::Scaled => {
                            require(multi[k] > 0, "no multi-unit stratum to average")?;
                            continue;
                        }
                        Lonely::Centered => {
                            for j in 0..p {
                                mean[j] = grand[k * p + j] / counts[k] as f64;
                            }
                        }
                    }
                } else {
                    mean.fill(0.);
                    for &u in &g.ids {
                        for j in 0..p {
                            mean[j] += sums[u * p + j] / n as f64;
                        }
                    }
                    scale *= n as f64 / (n - 1) as f64;
                    if matches!(self.lonely, Lonely::Scaled) {
                        scale *= 1. + single[k] as f64 / multi[k] as f64;
                    }
                }
                for &u in &g.ids {
                    for j in 0..p {
                        delta[j] = sums[u * p + j] - mean[j];
                    }
                    outer(&mut cov, &delta, &delta, scale);
                }
            }
            parents = l.count;
        }
        require(finite(&cov), "variance overflow")?;
        Ok(cov)
    }
}
