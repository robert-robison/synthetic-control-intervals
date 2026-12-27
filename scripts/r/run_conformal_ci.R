#!/usr/bin/env Rscript
# Aggregate conformal p-value AND interval, by inverting the test directly.
#
# augsynth::conformal_inf spends nearly all its time on per-period intervals
# (28 x 50 grid searches) and returns only an aggregate p-value, no aggregate
# interval. GeoLift's ConfIntervals inverts the aggregate test instead, which is
# what we want and is ~40x cheaper.
#
#   Rscript scripts/r/run_conformal_ci.R favorita 100 block

suppressMessages({
  .libPaths(c(file.path(Sys.getenv("HOME"), "R", "library"), .libPaths()))
  library(augsynth)
})

args  <- commandArgs(trailingOnly = TRUE)
panel <- if (length(args) >= 1) args[1] else "favorita"
nreps <- if (length(args) >= 2) as.integer(args[2]) else 100L
ctype <- if (length(args) >= 3) args[3] else "block"
alpha <- 0.05; GRID <- 60L; NS <- 1000L
N_PRE <- 180L; N_POST <- 28L

root <- normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=",
          commandArgs(trailingOnly = FALSE), value = TRUE)[1])), "..", ".."))
dat   <- read.csv(file.path(root, "results", sprintf("windows_%s.csv", panel)))
xcols <- grep("^x", names(dat), value = TRUE)
two_sided <- function(x) sum(abs(x))

agg_pval <- function(asc, h0) {
  wd <- asc$data
  wd$X <- cbind(wd$X, wd$y)            # fold the post window into the fit block
  wd$y <- matrix(1, nrow = nrow(asc$data$X), ncol = 1)
  augsynth:::compute_permute_pval(wd, asc, h0, ncol(asc$data$y),
                                  ctype, 1, NS, two_sided)
}

out <- data.frame()
for (r in head(sort(unique(dat$rep)), nreps)) {
  d <- dat[dat$rep == r, ]
  long <- rbind(
    data.frame(geo = 0L, period = d$t, outcome = d$y),
    do.call(rbind, lapply(seq_along(xcols), function(i)
      data.frame(geo = i, period = d$t, outcome = d[[xcols[i]]]))))
  long$trt <- as.integer(long$geo == 0L & long$period >= N_PRE)
  res <- tryCatch({
    asc <- augsynth(outcome ~ trt, geo, period, long, t_int = N_PRE,
                    progfunc = "None", scm = TRUE)
    att  <- predict(asc, att = TRUE)
    hat  <- mean(att[(N_PRE + 1):length(att)])
    sdev <- sqrt(mean(att[(N_PRE + 1):length(att)]^2))
    grid <- seq(hat - 4 * sdev, hat + 4 * sdev, length.out = GRID)
    keep <- grid[vapply(grid, function(h) agg_pval(asc, h), numeric(1)) >= alpha]
    data.frame(rep = r, att = hat, p0 = agg_pval(asc, 0),
               lo = if (length(keep)) min(keep) else NA_real_,
               hi = if (length(keep)) max(keep) else NA_real_)
  }, error = function(e) {
    cat("  rep", r, "failed:", conditionMessage(e), "\n")
    data.frame(rep = r, att = NA_real_, p0 = NA_real_, lo = NA_real_, hi = NA_real_)
  })
  out <- rbind(out, res)
}
out <- out[!is.na(out$p0), ]
out$reject <- out$p0 < alpha
out$width  <- out$hi - out$lo
f <- file.path(root, "results", sprintf("r_conformal_ci_%s.csv", panel))
write.csv(out, f, row.names = FALSE)
cat(sprintf("%-9s n=%3d  FPR=%5.1f%%  mean CI width=%.4f  (as %% lift: %.1f%%)\n",
            panel, nrow(out), 100 * mean(out$reject),
            mean(out$width, na.rm = TRUE),
            100 * (exp(mean(out$width, na.rm = TRUE) / 2) - 1)))
