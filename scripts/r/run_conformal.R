#!/usr/bin/env Rscript
# GeoLift's default inference: conformal (Chernozhukov-Wuthrich-Zhu) via
# augsynth::conformal_inf -- the same entry point GeoLift calls internally.
#
#   Rscript scripts/r/run_conformal.R favorita 50 block
#
# stat_func matches GeoLift's two-sided choice, sum(abs(x)).

suppressMessages({
  .libPaths(c(file.path(Sys.getenv("HOME"), "R", "library"), .libPaths()))
  library(augsynth)
})

args  <- commandArgs(trailingOnly = TRUE)
panel <- if (length(args) >= 1) args[1] else "favorita"
nreps <- if (length(args) >= 2) as.integer(args[2]) else 50L
ctype <- if (length(args) >= 3) args[3] else "block"
alpha <- 0.05
N_PRE <- 180L; N_POST <- 28L

root <- normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=",
          commandArgs(trailingOnly = FALSE), value = TRUE)[1])), "..", ".."))
dat  <- read.csv(file.path(root, "results", sprintf("windows_%s.csv", panel)))
xcols <- grep("^x", names(dat), value = TRUE)

two_sided <- function(x) sum(abs(x))   # GeoLift's stat_test = "Total"

reps <- head(sort(unique(dat$rep)), nreps)
out <- data.frame()
for (r in reps) {
  d <- dat[dat$rep == r, ]
  # long format: unit 0 = treated, 1..k = donors
  # NB: columns must NOT be named `unit`/`time` -- those collide with
  # augsynth()'s own argument names and break its non-standard evaluation.
  long <- rbind(
    data.frame(geo = 0L, period = d$t, outcome = d$y),
    do.call(rbind, lapply(seq_along(xcols), function(i)
      data.frame(geo = i, period = d$t, outcome = d[[xcols[i]]])))
  )
  long$trt <- as.integer(long$geo == 0L & long$period >= N_PRE)
  res <- tryCatch({
    asc <- augsynth(outcome ~ trt, geo, period, long, t_int = N_PRE,
                    progfunc = "None", scm = TRUE)
    ci <- augsynth:::conformal_inf(asc, alpha = alpha, stat_func = two_sided,
                                   type = ctype, ns = 1000, grid_size = 50)
    # p_val is c(rep(NA, t0), per-period p-values, null_p); the LAST element is
    # the aggregate test of H0: no effect over the whole post window.
    data.frame(rep = r, p = as.numeric(tail(ci$p_val, 1)),
               att = as.numeric(tail(ci$att, 1)))
  }, error = function(e) {
    cat("  rep", r, "failed:", conditionMessage(e), "\n")
    data.frame(rep = r, p = NA_real_, att = NA_real_)
  })
  out <- rbind(out, res[, c("rep", "p", "att")])
}
out <- out[!is.na(out$p), ]
out$reject <- out$p < alpha
outfile <- file.path(root, "results", sprintf("r_conformal_%s_%s.csv", panel, ctype))
write.csv(out, outfile, row.names = FALSE)
cat(sprintf("%-9s conformal type=%-5s n=%3d  FPR=%5.1f%%\n",
            panel, ctype, nrow(out), 100 * mean(out$reject)))
