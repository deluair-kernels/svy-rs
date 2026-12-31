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
target/release/svy mean --csv data/nhanes2.csv --columns strata,psu,finalwgt,age
target/release/svy ratio --csv data/nhanes2.csv --columns strata,psu,finalwgt,bpsystol,bpdiast
target/release/svy ols --csv data/nhanes2.csv --columns strata,psu,finalwgt,bpsystol,age,1 --domain female
target/release/svy mean taylor < survey.csv
target/release/svy ols jkn < regression.csv
target/release/svy quantile taylor 0.5 2.0 < survey.csv
target/release/svy mean sdr < replicate_weights.csv
```

Use `--columns` for headered CSV from a file or stdin. List stratum, PSU, weight, outcome and then any model columns. For a ratio, append the denominator. For a regression, use a literal `1` for the intercept. Select optional columns with `--domain NAME` and `--fraction NAME`. Unselected columns may be empty. Selected numeric fields must be complete. The CLI handles quoted fields, reused PSU labels and unsorted designs. Choose `--lonely error|centered|scaled|certainty` and set `--workers N` for parallel estimators.

Without `--columns`, read headerless numeric CSV from stdin in the order `stratum,psu,fraction,weight,domain,y`. Use integer IDs, zero for a WR fraction and 0/1 for domain membership. Append the design matrix columns for regression or absolute replicate weights for SDR. Output is JSON with estimates, standard errors, flattened row-major covariance and degrees of freedom. The CLI covers one stage. It defaults to Taylor estimation and rejects noncertainty singleton strata unless a policy is supplied. Generated methods include `brr`, `fay` (0.5), `jkn` and `bootstrap` (500 draws, seed 42).

## Variance conventions

For weighted PSU influence totals $z_{hi}$, the Binder–Fuller Taylor contribution is

$$
V_h = \left(\prod_{a\in ancestors(h)} f_a\right)(1-f_h)
\frac{n_h}{n_h-1}\sum_i(z_{hi}-\bar z_h)(z_{hi}-\bar z_h)^T.
$$

A WR stage therefore suppresses descendants. Lonely PSUs can trigger an error, count as certainty units, center on the parent-wide PSU mean or receive the average variance of multi-unit strata. First-stage degrees of freedom equal PSUs minus strata. See the [Stata variance estimation manual](https://www.stata.com/manuals/svyvarianceestimation.pdf).

Replicate covariance is $\sum_r c_r(\hat\theta_r-b)(\hat\theta_r-b)^T$. The default CLI center is the full estimate. BRR uses orthogonal Sylvester signs and $c_r=1/[R(1-\rho)^2]$. JKn deletes one PSU, inflates its peers and uses $(1-f_h)(n_h-1)/n_h$. Rao–Wu–Yue resampling takes $n_h-1$ draws with replacement and shrinks the rescaled counts toward one by $\sqrt{1-f_h}$. Bootstrap scaling is $1/R$ for full centering and $1/(R-1)$ for average centering. JKn average centering is stratum-specific. Census SDR uses $4/R$.

Calibration solves $\sum_i w_i g(x_i^T\lambda)x_i=T$ by damped Newton iteration with $g(t)=1+t$ or $\exp(t)$. DEFF divides design variance by SRS variance without replacement. DEFT takes the square root of the ratio against SRS with replacement. For contrast covariance ratio $D=V_{SRS}^{-1}V$, the second-order Rao–Scott test divides the SRS quadratic form by $\mathrm{tr}(D)$ and uses F degrees of freedom $\nu=\mathrm{tr}(D)^2/\mathrm{tr}(D^2)$ and $\nu\,df$.

## Empirical results

[Source files, design definitions and checksums](data/MANIFEST.md) · [Machine-readable receipt](benchmarks/results.json)

NHANES II uses the saved Stata design. SIPP uses unit weights, strata defined by decade of age and clusters of up to 30 consecutive records within each decade. Its means describe the replication extract. Its SEs illustrate that constructed design and have no national interpretation.

<!-- results:start -->
Across 17 cases, the largest absolute difference from Rust was `7.105e-14` for Stata and `3.581e-12` for R. Comparisons cover every point estimate, standard error and covariance entry.

| Extract | Statistic | Estimate | SE |
|---|---|---:|---:|
| NHANES II | Mean age (years) | 42.252642 | 0.302669 |
| NHANES II | Weighted count of women | 60,998,033 | 1,396,159 |
| NHANES II | Systolic / diastolic pressure, ratio of totals | 1.566898 | 0.004993 |
| NHANES II | Systolic pressure per year of age, adjusted for sex | 0.644262 | 0.016146 |
| NHANES II | High BP log odds per year of age, adjusted for sex | 0.050913 | 0.001568 |
| NHANES II | Systolic pressure per year of age among women | 0.808241 | 0.022382 |
| SIPP | 401(k) participation share | 0.261624 | 0.019015 |
| SIPP | 401(k) eligibility share | 0.371357 | 0.026409 |
| SIPP | Mean age (years) | 41.060212 | 0.050200 |

### Weighted mean age and Taylor variance

Apple M4, macOS-26.7.5-arm64-arm-64bit. rustc 1.101.0 (4fe83d837 2026-12-22), Apple clang version 21.0.0 (clang-2100.3.34.2), StataNow 19.5 SE, R version 4.6.2 (2026-10-29) survey 4.5, Python 3.12.13 with NumPy 2.6.0.

| Rows | Engine | Compute ms | Speedup | Wall ms | Speedup |
|---:|---|---:|---:|---:|---:|
| 10,351 | Rust | 0.0007583417 | 1.000× | 1.550208 | 1.000× |
| 10,351 | Clang | 0.0015731 | 2.074× | 1.76725 | 1.140× |
| 10,351 | Python / NumPy | 0.007741583 | 10.209× | 152.4588 | 98.347× |
| 10,351 | R survey | 5.92 | 7,806.507× | 477.5262 | 308.040× |
| 10,351 | StataNow SE | 11.3 | 14,900.934× | 698.1343 | 450.349× |
| 500,000 | Rust | 0.07256208 | 1.000× | 14.68329 | 1.000× |
| 500,000 | Clang | 0.112976 | 1.557× | 36.26796 | 2.470× |
| 500,000 | Python / NumPy | 0.2298722 | 3.168× | 168.6437 | 11.485× |
| 500,000 | R survey | 135 | 1,860.476× | 1781.203 | 121.308× |
| 500,000 | StataNow SE | 151 | 2,080.977× | 996.231 | 67.848× |

### ACS regression check

Ohio ACS, 121,729 people and 80 replicate weights. Rust, Clang and NumPy returned mean age `40.16976947522619` and SDR variance `0.0003244271068388706`. Medians over 11 in-memory calls were 0.814 ms, 0.827 ms, 2.3609 ms respectively.
<!-- results:end -->

## Reproduction and interpretation

Run `./scripts/verify.sh` from the checkout. It runs formatting, Clippy, release tests, the ACS checks, live Stata and R comparisons and the five-engine benchmark. A successful run refreshes the receipt and both sets of tables locally. The script requires Rust with edition 2024 support, rustfmt, Clippy, Clang, StataNow 19.5 SE, Rscript with survey, and Python with NumPy, SciPy and pandas. Set `STATA` and `PYTHON` to override the macOS batch executable and scientific environment paths. The first run caches the [2023 ACS Ohio person archive](https://www2.census.gov/programs-surveys/acs/data/pums/2023/1-Year/csv_poh.zip) under `target/` and checks its SHA-256.

- The [Stata](benchmarks/parity.do) and [R](benchmarks/parity.R) checks use an absolute tolerance of `1e-10` with no relative allowance. Regression output follows predictor order with the intercept last. The domain fit retains the complete PSU structure. Separate exercises collapse the first stratum to a singleton or set every sampling fraction to 0.25.
- JKn uses each package’s native stratified jackknife. For BRR, Fay and the survey bootstrap, [Python](benchmarks/empirical.py) independently builds the same absolute replicate weights as Rust for both reference engines. This checks the estimates and full-sample-centered variances with matched draws. Stata uses `svy, double:` to retain replicate precision. The comparison does not test agreement between packages’ random number generators.
- The timed task is one age mean and its Taylor variance. All engines read the same ordered CSV projection of strata, PSU, final weight and age. The stress panel cycles through the records to exactly 500,000 rows, truncates the final copy and sorts by stratum and PSU. Repeated records keep their identifiers. This panel measures throughput only.
- Compute times are medians of seven batches after one warm-up, divided by calls per batch. Batch sizes in the receipt account for timer resolution. Setup includes parsing, design construction and any lossless conversion. Wall times are medians of seven fresh processes per engine, including setup and one estimate each. Rust and Clang launch back to back, alternating order each round. The other three engines run in a separate group with the same reversal. Speedup divides the reference median by the Rust median. Process startup and system load can dominate short runs.
- Rust and C use one worker on the extract and two on the stress panel, including thread startup in compute time. Rust uses native CPU features and Clang uses `-O3 -mcpu=native`. Rust packs eligible integer columns into separate 32-bit arrays with bounded lane sums. The C reference uses double precision and a fixed four-column reader. NumPy uses grouped reductions. R and Stata run general survey commands. The timing gate requires Rust medians no higher than Clang for both measures on each panel.
- `PairedMean` needs two contiguous PSUs per ordered stratum. Its row loops allocate no memory. Nonintegral data use floating-point accumulation. Other layouts, fractions and domains use the general design. Timings do not predict the performance of regression or replicate refits.

## Scope

Generated replicate designs resample first-stage PSUs. Use agency weights for specialized designs. Signed ACS replicate weights are retained for means. Quantiles and calibration require nonnegative input weights, and linear calibration rejects negative fitted weights. Sparse domains can leave a replicate unidentified, which returns an error. Density-based quantile inference assumes a continuous distribution near the target. The general regression solver uses dense normal equations with scaled pivoting, so rescale ill-conditioned predictors. The parity checks cover these specifications only. The CLI reads CSV and does not parse Stata syntax or DTA files.

[Code map and verification receipts](docs/CODEBASE_LEDGER.md) · [MIT license](LICENSE)
