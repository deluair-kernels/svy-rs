# Codebase ledger

## Core modules

All paths below are relative to [svy-core/src](../crates/svy-core/src). The crate forbids unsafe code. Dense matrix storage is row-major and replicate weights are contiguous by replicate.

| Module | Contract and algorithm |
|---|---|
| `lib.rs` | Estimates, standard errors, dense outer products and scaled partial-pivot inversion |
| `paired.rs` | Reusable paired-PSU WR mean with bounded integer or floating-point lanes, scoped workers and ordered reduction |
| `design.rs` | Intern parent, stratum and unit IDs. Sum weighted influences by unit. Apply stage FPC products and singleton policy |
| `models.rs` | Weighted means, totals, ratios, CDF quantiles, damped canonical GLMs, baseline multinomial choice and 2SLS with first-stage derivatives |
| `replicate.rs` | Sylvester BRR, Fay, compact delete-one instructions, seeded rescaled bootstrap, supplied weights, fused SDR and reusable Givens QR blocks |
| `calibration.rs` | Linear and entropy calibration, implicit differentiation, replicate recalibration and cell scaling |
| `inference.rs` | Weighted SRS covariance, DEFF/DEFT, contrast and independence tests, trace moment matching and incomplete-beta F tails |

The [CLI](../crates/svy-cli/src/main.rs) reads named CSV or the original positional stdin format. The separate [kernel](../crates/svy-cli/src/kernel.rs) loads data before starting its clock. The [local gate](../scripts/verify.sh) rejects hosted workflows, checks formatting and Clippy, runs release tests, builds both binaries and runs [cross-language verification](../benchmarks/check.py).

## Verification receipts

The release gate runs all 17 [integration tests](../crates/svy-core/tests/survey.rs).

- Design checks cover empty domains, preserved degrees of freedom, nested reused labels, two-stage FPC products, singleton policies and invalid fractions.
- Replication checks cover exact total variances, unequal JKn strata, agreement across worker counts, signed SDR weights and shared QR against independent weighted refits.
- Model checks cover multinomial log odds, kernel quantile density, IV equivalence to OLS with identical instruments, singular fits and finite-difference derivatives for overidentified IV.
- Calibration checks cover crossing margins, known-cell totals, empty cells, zero residual variance for controls and recalibration inside replicates.
- Inference checks cover SRS equality, DEFF and DEFT denominators, contrasts, a balanced contingency table and an F survival probability from SciPy.

## 2026-12-30, live empirical verification

The [receipt](../benchmarks/results.json) contains raw batches, wall runs, checksums and engine versions. Each reference vector stores estimates, standard errors and row-major covariance in that order. See the [manifest](../data/MANIFEST.md) for source vintages and the constructed SIPP design. The [README](../README.md#empirical-results) carries the estimates and speed ratios from the same run.

<!-- results:start -->
Across 17 cases, the largest absolute difference from Rust was `7.105e-14` for Stata and `3.581e-12` for R. Comparisons cover every point estimate, standard error and covariance entry.

| Rows | Mode | Rust ms | Clang ms | NumPy ms | R ms | Stata ms |
|---:|---|---:|---:|---:|---:|---:|
| 10,351 | compute | 0.0007583417 | 0.0015731 | 0.007741583 | 5.92 | 11.3 |
| 10,351 | wall | 1.550208 | 1.76725 | 152.4588 | 477.5262 | 698.1343 |
| 500,000 | compute | 0.07256208 | 0.112976 | 0.2298722 | 135 | 151 |
| 500,000 | wall | 14.68329 | 36.26796 | 168.6437 | 1781.203 | 996.231 |
<!-- results:end -->

- Stata’s default replicate storage lost precision in the NHANES JKn check. `svy, double:` restores agreement. BRR, Fay and rescaled bootstrap use matched weights. The singleton and FPC exercises modify the design only for parity testing.
- The CLI’s paired mean path checks ordered contiguous pairs. For integer inputs the product bound protects 64 additions per lane before widening, and all totals must fit the exact integer range of a double. Other numeric inputs use floating-point lanes. The full design handles unpaired and unordered units.
- The stress panel repeats NHANES rows and keeps PSU IDs. The timing comparison covers one Taylor mean only. The Clang baseline uses doubles. The gate compares both compute and fresh-process medians and can be sensitive to other work on the host.
- ACS workers claim replicates dynamically and reduce in input order. ACS estimation still uses 80 published SDR weights. The first 1,000 Ohio records with household clustering remain a separate numerical check of coefficients and full Taylor covariance against NumPy and SciPy.
