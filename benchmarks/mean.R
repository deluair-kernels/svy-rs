suppressPackageStartupMessages(library(survey))
args <- commandArgs(TRUE)
d <- read.csv(args[1], colClasses="numeric")
batch <- as.integer(args[2])
design <- svydesign(~psu, strata=~strata, weights=~finalwgt, data=d, nest=TRUE)
fit <- svymean(~age, design)
cat(sprintf("%.17g %.17g\n", coef(fit), vcov(fit)))
if (batch > 0) {
    for (i in 1:7) {
        start <- proc.time()[["elapsed"]]
        for (j in seq_len(batch)) fit <- svymean(~age, design)
        cat(sprintf("%.17g\n", (proc.time()[["elapsed"]] - start)*1000/batch))
    }
}
