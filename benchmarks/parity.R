suppressPackageStartupMessages(library(survey))
out <- file("r.txt", "w")
writeLines(paste(R.version.string, "survey", packageVersion("survey")), out)
record <- function(name, fit) {
    order <- seq_along(coef(fit))
    if (inherits(fit, "svyglm")) order <- c(order[-1], 1)
    values <- c(coef(fit)[order], SE(fit)[order], t(vcov(fit)[order, order, drop=FALSE]))
    writeLines(paste(c(name, sprintf("%.17g", values)), collapse=" "), out)
}
d <- read.csv("../data/nhanes2.csv")
d$unit <- ifelse(d$strata == 1, 1, d$psu)
d$fraction <- .25
design <- svydesign(~psu, strata=~strata, weights=~finalwgt, data=d, nest=TRUE)
record("mean", svymean(~age, design))
record("total", svytotal(~female, design))
record("ratio", svyratio(~bpsystol, ~bpdiast, design))
record("ols", svyglm(bpsystol ~ age + female, design))
record("logit", svyglm(highbp ~ age + female, design, family=quasibinomial(),
                       control=glm.control(epsilon=1e-14)))
record("domain", svyglm(bpsystol ~ age, subset(design, female == 1)))
record("fpc", svymean(~age, svydesign(~psu, strata=~strata, weights=~finalwgt,
                                     fpc=~fraction, data=d, nest=TRUE)))
single <- svydesign(~unit, strata=~strata, weights=~finalwgt, data=d, nest=TRUE)
policies <- c(centered="adjust", scaled="average", certainty="certainty")
for (policy in names(policies)) {
    options(survey.lonely.psu=policies[[policy]])
    record(policy, svymean(~age, single))
}
record("jkn", svymean(~age, as.svrepdesign(design, type="JKn", mse=TRUE)))
w <- read.csv("weights.csv")
stopifnot(all(w$rowid == seq_len(nrow(d))))
for (method in c("brr", "fay", "bootstrap")) {
    prefix <- if (method == "bootstrap") "boot" else method
    rw <- as.matrix(w[, startsWith(names(w), prefix)])
    args <- switch(method, brr=list(type="BRR"), fay=list(type="Fay", rho=.5),
                   bootstrap=list(type="bootstrap", scale=1/ncol(rw), rscales=rep(1,ncol(rw))))
    rep <- do.call(svrepdesign, c(list(data=d, weights=~finalwgt, repweights=rw,
                                       degf=degf(design), combined.weights=TRUE, mse=TRUE), args))
    record(method, svymean(~age, rep))
}
s <- read.csv("sipp.csv")
sipp <- svydesign(~psu, strata=~strata, weights=~w, data=s, nest=TRUE)
for (y in c("p401","e401","age")) record(paste0("sipp_",y), svymean(reformulate(y), sipp))
close(out)
