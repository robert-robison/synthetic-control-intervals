#!/usr/bin/env Rscript
# Chernozhukov, Wuthrich & Zhu's debiased t-test for the average effect, on the
# exported placebo windows. Runs the authors' own code: sc.cf() from their
# scinference package, sourced from a clone pinned at commit 567c688 (the
# package itself will not install here -- it Imports CVXR, which needs system
# libraries -- but sc.cf() and sc() only need limSolve).
#
#   git clone https://github.com/kwuthrich/scinference data/vendor/scinference
#   git -C data/vendor/scinference checkout 567c6889ce0a1d269a62d415b88aa6baf723a3fe
#   Rscript scripts/r/run_ttest.R favorita 500 3
#
# Third argument is K, the number of cross-fitting blocks. K = 3 is fixed by
# PREREGISTRATION.md: the paper's recommended "useful and robust benchmark".
# The interval is t with K-1 df, as in scinference(); alpha = 0.05.

suppressMessages({
  .libPaths(c(file.path(Sys.getenv("HOME"), "R", "library"), .libPaths()))
  library(limSolve)
})

args  <- commandArgs(trailingOnly = TRUE)
panel <- if (length(args) >= 1) args[1] else "favorita"
nreps <- if (length(args) >= 2) as.integer(args[2]) else 500L
K     <- if (length(args) >= 3) as.integer(args[3]) else 3L
ALPHA <- 0.05
N_PRE  <- as.integer(Sys.getenv("N_PRE", "180"))
N_POST <- as.integer(Sys.getenv("N_POST", "28"))

root <- normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=",
          commandArgs(trailingOnly = FALSE), value = TRUE)[1])), "..", ".."))
vendor <- file.path(root, "data", "vendor", "scinference", "R")
for (f in c("estimators.R", "ttest.R")) source(file.path(vendor, f))

dat   <- as.data.frame(data.table::fread(file.path(root, "results", sprintf("windows_%s.csv", panel))))
xcols <- grep("^x", names(dat), value = TRUE)

out <- data.frame()
for (r in head(sort(unique(dat$rep)), nreps)) {
  d  <- dat[dat$rep == r, ]
  Y1 <- d$y
  # Replicates can have fewer eligible donors than the widest one in the file,
  # which pads them with an all-NA column. Drop it, per replicate.
  Y0 <- as.matrix(d[, xcols[colSums(is.na(d[, xcols, drop = FALSE])) == 0]])
  res <- tryCatch({
    o  <- sc.cf(Y1, Y0, T1 = N_POST, T0 = N_PRE, K = K, lsei_type = 1)
    q  <- qt(1 - ALPHA / 2, df = K - 1)
    data.frame(rep = r, att = o$tau.hat, se = o$se.hat,
               lo = o$tau.hat - q * o$se.hat, hi = o$tau.hat + q * o$se.hat)
  }, error = function(e) {
    cat("  rep", r, "failed:", conditionMessage(e), "\n")
    data.frame(rep = r, att = NA_real_, se = NA_real_, lo = NA_real_, hi = NA_real_)
  })
  out <- rbind(out, res)
}
out$reject <- (out$lo > 0) | (out$hi < 0)
dest <- file.path(root, "results", sprintf("ttest_k%d_%s.csv", K, panel))
write.csv(out, dest, row.names = FALSE)
ok <- !is.na(out$reject)
w  <- (out$hi - out$lo)[ok]
cat(sprintf("%-9s K=%d n=%d  FPR=%5.1f%%  width=%.4f  (lift %.1f%%)\n", panel, K,
            sum(ok), 100 * mean(out$reject[ok]), mean(w), 100 * (exp(mean(w) / 2) - 1)))
cat("wrote", dest, "\n")
