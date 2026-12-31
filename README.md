# svy-rs

Design-based estimation for complex surveys in Rust. The core has no third-party dependencies. A model supplies a weighted fit and a row-major matrix of weighted influences. The same design can then estimate covariance for totals, means, regressions, choices or quantiles.

## Use the library

Add `svy-core = { git = "https://github.com/deluair/svy-rs" }` under `[dependencies]`. The following function takes aligned survey columns and a domain indicator.

```rust
use svy_core::{Design, Estimate, Lonely, Mean, Result, Stage};

fn domain_mean(y: &[f64], weights: &[f64], stratum: &[u64],
               psu: &[u64], domain: &[bool]) -> Result<Estimate> {
    let stage = Stage { strata: stratum, units: psu, fractions: None };
    let design = Design::new(weights, &[stage], Lonely::Error)?;
    design.taylor(&Mean(y), Some(domain))
}
```

Pass stages from outermost to innermost. IDs are local to each parent and stratum. Supply final analysis weights and optional stage sampling fractions `n_h / N_h` constant within each nested stratum. `None` means sampling with replacement. All columns must be finite. A domain mask zeroes weights while retaining the original PSU counts, empty domain PSUs and design degrees of freedom.

- `Glm` fits Gaussian identity, binomial logit and Poisson log models. `Multinomial` uses class zero as the baseline. `Iv` fits weighted 2SLS with an explicit instrument matrix. Supply row-major covariates including any intercept.
- `Quantile` inverts the weighted empirical CDF and uses a Gaussian density estimate with a user-specified bandwidth for Taylor inference.
- `design.replicates(Method::JKn)?.estimate(&model, domain, workers, Center::Full)` refits a model on scoped threads. `Replicates::ols` shares PSU QR factors. `Supplied` accepts replicate-major absolute weights, one variance multiplier per replicate and explicit degrees of freedom. `sdr_mean` is the fused Census mean kernel.
- `Calibration` accepts independent auxiliary columns and known totals. Use `Distance::Entropy` for raking and `Distance::Linear` for GREG. Use `Calibration::taylor` for residualized influences or wrap the model in `Calibrated` for replicate refits. Put the mask inside the wrapper and pass `None` to the outer estimator. `poststratify` handles disjoint cells directly.
- `Design::srs_wr` computes an SRS reference covariance from the weighted empirical population. Pass it to `Estimate::design_effects` or `Estimate::test`. The latter tests linear contrasts against a specified null. `independence` tests two categorical variables.

## Command line

```sh
cargo build --release --bin svy
target/release/svy mean taylor < survey.csv
target/release/svy ols jkn < regression.csv
target/release/svy quantile taylor 0.5 2.0 < survey.csv
target/release/svy mean sdr < replicate_weights.csv
```

Read headerless numeric CSV from stdin in the order `stratum,psu,fraction,weight,domain,y`. Use integer IDs, zero for a WR fraction and 0/1 for domain membership. Append the design matrix columns for regression or absolute replicate weights for SDR. Output is JSON with estimates, standard errors, flattened row-major covariance and degrees of freedom. The CLI covers one stage, errors on noncertainty singleton strata and defaults to Taylor. Generated methods include `brr`, `fay` (0.5), `jkn` and `bootstrap` (500 draws, seed 42).

## Variance conventions

For weighted PSU influence totals $z_{hi}$, the Binder–Fuller Taylor contribution is

$$
V_h = \left(\prod_{a\in ancestors(h)} f_a\right)(1-f_h)
\frac{n_h}{n_h-1}\sum_i(z_{hi}-\bar z_h)(z_{hi}-\bar z_h)^T.
$$

A WR stage therefore suppresses descendants. Lonely PSUs can trigger an error, count as certainty units, center on the parent-wide PSU mean or receive the average variance of multi-unit strata. First-stage degrees of freedom equal PSUs minus strata. See the [Stata variance estimation manual](https://www.stata.com/manuals/svyvarianceestimation.pdf).

Replicate covariance is $\sum_r c_r(\hat\theta_r-b)(\hat\theta_r-b)^T$. The default CLI center is the full estimate. BRR uses orthogonal Sylvester signs and $c_r=1/[R(1-\rho)^2]$. JKn deletes one PSU, inflates its peers and uses $(1-f_h)(n_h-1)/n_h$. Rao–Wu–Yue resampling takes $n_h-1$ draws with replacement and shrinks the rescaled counts toward one by $\sqrt{1-f_h}$. Bootstrap scaling is $1/R$ for full centering and $1/(R-1)$ for average centering. JKn average centering is stratum-specific. Census SDR uses $4/R$.

Calibration solves $\sum_i w_i g(x_i^T\lambda)x_i=T$ by damped Newton iteration with $g(t)=1+t$ or $\exp(t)$. DEFF divides design variance by SRS variance without replacement. DEFT takes the square root of the ratio against SRS with replacement. For contrast covariance ratio $D=V_{SRS}^{-1}V$, the second-order Rao–Scott test divides the SRS quadratic form by $\mathrm{tr}(D)$ and uses F degrees of freedom $\nu=\mathrm{tr}(D)^2/\mathrm{tr}(D^2)$ and $\nu\,df$.

## Local verification and benchmark

Run `scripts/verify.sh` with Rust 2024 support, rustfmt, Clippy, Clang, Python 3, NumPy and SciPy. The first run downloads the [2023 ACS Ohio person file](https://www2.census.gov/programs-surveys/acs/data/pums/2023/1-Year/csv_poh.zip) into `target/` and checks its SHA-256. All checks run locally.

The [recorded run](benchmarks/results.json) estimates mean age and its SDR variance from 121,729 people and 80 replicate weights on an Apple M4. Each process warms up twice and times 11 in-memory calls. Timings include worker startup and reduction, excluding input parsing, compilation and process startup.

| Implementation | Median ms | Reference time / Rust time |
|---|---:|---:|
| Rust release, 8 workers | 0.889 | 1.00× |
| Clang -O3, 8 workers | 0.894 | 1.01× |
| NumPy, 1 BLAS thread | 2.683 | 3.02× |

All three returned mean `40.16976947522619` and variance `0.0003244271068388706` with exact floating-point equality. Rust and C are effectively tied. These timings cover only this kernel. No Stata timing was collected.

## Scope

Generated replicate designs resample first-stage PSUs. Use agency weights for specialized designs. Signed ACS replicate weights are retained for means. Quantiles and calibration require nonnegative input weights, and linear calibration rejects negative fitted weights. Sparse domains can leave a replicate unidentified, which returns an error. Density-based quantile inference assumes a continuous distribution near the target. The general regression solver uses dense normal equations with scaled pivoting, so rescale ill-conditioned predictors. The library implements the documented conventions here and has no Stata parser or certified Stata parity suite.

[Code map and verification receipts](docs/CODEBASE_LEDGER.md) · [MIT license](LICENSE)
