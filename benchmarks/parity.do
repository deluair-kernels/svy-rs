version 19.5
set more off
file open out using stata.txt, write replace
assert c(SE) == 1 & c(MP) == 0
file write out "StataNow " (c(stata_version)) " SE" _n

program define record
    args name
    matrix b = e(b)
    matrix V = e(V)
    file write out "`name'"
    local k = colsof(b)
    forvalues j = 1/`k' {
        file write out " " %25.17g (b[1,`j'])
    }
    forvalues j = 1/`k' {
        file write out " " %25.17g (sqrt(V[`j',`j']))
    }
    forvalues i = 1/`k' {
        forvalues j = 1/`k' {
            file write out " " %25.17g (V[`i',`j'])
        }
    }
    file write out _n
end

import delimited using ../data/nhanes2.csv, clear numericcols(_all) asdouble
svyset psu [pw=finalwgt], strata(strata)
svy: mean age
record mean
svy: total female
record total
svy: ratio bpsystol/bpdiast
record ratio
svy: regress bpsystol age female
record ols
svy: logit highbp age female, tolerance(1e-13) ltolerance(1e-15)
record logit
svy, subpop(female): regress bpsystol age
record domain
generate double fraction = .25
svyset psu [pw=finalwgt], strata(strata) fpc(fraction)
svy: mean age
record fpc
generate unit = cond(strata == 1, 1, psu)
foreach policy in centered scaled certainty {
    svyset unit [pw=finalwgt], strata(strata) singleunit(`policy')
    svy: mean age
    record `policy'
}
svyset psu [pw=finalwgt], strata(strata) vce(jackknife) mse
svy, double: mean age
record jkn

generate rowid = _n
tempfile base
save `base'
import delimited using weights.csv, clear asdouble
merge 1:1 rowid using `base', assert(match) nogen
svyset [pw=finalwgt], brrweight(brr*) vce(brr) mse
svy, double: mean age
record brr
svyset [pw=finalwgt], brrweight(fay*) fay(.5) vce(brr) mse
svy, double: mean age
record fay
svyset [pw=finalwgt], bsrweight(boot*) vce(bootstrap) mse
svy, double: mean age
record bootstrap

import delimited using sipp.csv, clear asdouble
svyset psu [pw=w], strata(strata)
foreach y in p401 e401 age {
    svy: mean `y'
    record sipp_`y'
}
file close out
