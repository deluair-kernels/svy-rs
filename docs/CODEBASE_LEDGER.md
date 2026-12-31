# Codebase ledger

## Core modules

All paths below are relative to [svy-core/src](../crates/svy-core/src). The crate forbids unsafe code. Dense matrix storage is row-major and replicate weights are contiguous by replicate.

| Module | Contract and algorithm |
|---|---|
| `lib.rs` | Estimates, standard errors, dense outer products and scaled partial-pivot inversion |
| `design.rs` | Intern parent, stratum and unit IDs. Sum weighted influences by unit. Apply stage FPC products and singleton policy |
| `models.rs` | Weighted means, totals, CDF quantiles, damped canonical GLMs, baseline multinomial choice and 2SLS with first-stage derivatives |
| `replicate.rs` | Sylvester BRR, Fay, compact delete-one instructions, seeded rescaled bootstrap, supplied weights, fused SDR and reusable Givens QR blocks |
| `calibration.rs` | Linear and entropy calibration, implicit differentiation, replicate recalibration and cell scaling |
| `inference.rs` | Weighted SRS covariance, DEFF/DEFT, contrast and independence tests, trace moment matching and incomplete-beta F tails |

The [CLI](../crates/svy-cli/src/main.rs) parses numeric stdin. The separate [kernel](../crates/svy-cli/src/kernel.rs) loads data before starting its clock. The [local gate](../scripts/verify.sh) rejects hosted workflows, checks formatting and Clippy, runs release tests, builds both binaries and runs [cross-language verification](../benchmarks/check.py).

## Verification receipts

The publication run of `scripts/verify.sh` exited 0. All 17 [integration tests](../crates/svy-core/tests/survey.rs) passed.

- Design checks cover empty domains, preserved degrees of freedom, nested reused labels, two-stage FPC products, singleton policies and invalid fractions.
- Replication checks cover exact total variances, unequal JKn strata, agreement across worker counts, signed SDR weights and shared QR against independent weighted refits.
- Model checks cover multinomial log odds, kernel quantile density, IV equivalence to OLS with identical instruments, singular fits and finite-difference derivatives for overidentified IV.
- Calibration checks cover crossing margins, known-cell totals, empty cells, zero residual variance for controls and recalibration inside replicates.
- Inference checks cover SRS equality, DEFF and DEFT denominators, contrasts, a balanced contingency table and an F survival probability from SciPy.

The [benchmark receipt](../benchmarks/results.json) records the Census archive digest, host, versions, all 11 samples per implementation and exact matching mean and variance. The checker also compares CLI coefficients and full Taylor covariance against SciPy and NumPy on the first 1,000 Ohio records with household clustering for numerical testing. ACS population inference uses the published replicate weights. No independent Stata run was performed.
