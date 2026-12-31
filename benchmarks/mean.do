version 19.5
args dataset batch
quietly import delimited using "`dataset'", clear asdouble
quietly svyset psu [pw=finalwgt], strata(strata)
quietly svy: mean age
file open out using timing.txt, write replace
file write out %25.17g (_b[age]) " " %25.17g (_se[age]^2) _n
if `batch' > 0 {
    forvalues i = 1/7 {
        timer clear 1
        timer on 1
        forvalues j = 1/`batch' {
            quietly svy: mean age
        }
        timer off 1
        quietly timer list 1
        file write out %25.17g (1000*r(t1)/`batch') _n
    }
}
file close out
