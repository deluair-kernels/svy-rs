# Public microdata

Verified 2026-12-30 (US Eastern). Digests cover the committed CSV bytes, including headers.

| File | Rows | Columns | SHA-256 |
|---|---:|---:|---|
| nhanes2.csv | 10,351 | 58 | `cdea54140e4d671e90cf0d347f45e425ff86c6f5f5dcb99631d85a04655457c3` |
| sipp1991_401k.csv | 9,915 | 14 | `d4d4a8a4a06f7ebf89b9b9b96139ef0c2ca31178be728770d6c747f8dc8f51c4` |

## NHANES II

[Stata Press release 19 example data](https://www.stata-press.com/data/r19/nhanes2.dta), file vintage 20 December 2024. StataNow 19.5 SE exported all observations in file order with `webuse nhanes2, clear` and `export delimited using nhanes2.csv, nolabel replace`. Blank cells represent missing values. The saved design specifies PSU `psu` nested in `strata` with sampling weight `finalwgt`. The analysis uses complete integer columns. The singleton and finite population exercises deliberately modify the design.

## SIPP 1991

[401(k) replication extract](https://raw.githubusercontent.com/VC2015/DMLonGitHub/master/sipp1991.dta) from the 1991 Survey of Income and Program Participation. Source DTA SHA-256 `1123d5f0abf6adae1d8e200f756d2a22b0ce0ce30cb228e69342a0098e57b4b2`. All column values and row order in the staged CSV were compared with pandas read_stata with categorical conversion disabled.

This extract lacks agency design fields. For a reproducible cluster exercise only, group ages by integer decade, number consecutive blocks of 30 records from zero within each decade in source order, retain the final partial block and assign unit weights. The resulting strata and PSUs are artificial. The means describe the extract. The exercise cannot estimate national sampling uncertainty.
