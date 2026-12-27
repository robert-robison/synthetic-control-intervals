#!/usr/bin/env Rscript
# How much does CausalImpact's level prior decide the fitted drift?
#
# Rebuilds CausalImpact's model in bsts -- the same pre-period standardisation,
# the same local level, a spike-and-slab regression on the donors -- and fits
# sigma.level under two prior guesses (0.01, 0.1) at two prior weights:
# CausalImpact's own 32 pseudo-observations, and 1. If the data carried the
# information, the two guesses would converge. Writes
# results/causalimpact_level_prior_check.csv.
#
#   Rscript scripts/r/check_level_prior.R

suppressMessages({
  .libPaths(c(file.path(Sys.getenv("HOME"), "R", "library"), .libPaths()))
  library(bsts)
})

fit_sigma <- function(d, npre, guess, n) {
  y <- d$y
  xs <- as.matrix(d[, grep("^x", names(d))])
  xs <- xs[, colSums(is.na(xs)) == 0, drop = FALSE]
  ys <- (y - mean(y[1:npre])) / sd(y[1:npre])
  xs <- scale(xs, center = colMeans(xs[1:npre, ]), scale = apply(xs[1:npre, ], 2, sd))
  ys[(npre + 1):length(ys)] <- NA
  ss <- AddLocalLevel(list(), ys, sigma.prior = SdPrior(guess, sample.size = n, upper.limit = 1))
  m <- bsts(ys ~ ., data = data.frame(ys = ys, xs), state.specification = ss, niter = 2000,
            ping = 0, seed = 1, expected.model.size = 1, expected.r2 = 0.8, prior.df = 50)
  median(m$sigma.level[-(1:500)])
}

windows <- list(c("Favorita, daily", "windows_favorita.csv", 180),
                c("M5, daily", "windows_m5.csv", 180),
                c("Favorita, weekly", "windows_favorita-W4-d30-t1.csv", 26),
                c("M5, weekly", "windows_m5-W4-d30-t1.csv", 26))
out <- data.frame()
for (spec in windows) {
  d <- read.csv(file.path("results", spec[2]))
  npre <- as.integer(spec[3])
  for (r in 0:1) {
    dd <- d[d$rep == r, ]
    v <- sapply(list(c(0.01, 32), c(0.1, 32), c(0.01, 1), c(0.1, 1)),
                function(p) fit_sigma(dd, npre, p[1], p[2]))
    cat(sprintf("%-16s rep %d | weight 32: %.3f %.3f | weight 1: %.3f %.3f\n",
                spec[1], r, v[1], v[2], v[3], v[4]))
    out <- rbind(out, data.frame(window = spec[1], rep = r,
                                 w32_guess001 = v[1], w32_guess01 = v[2],
                                 w1_guess001 = v[3], w1_guess01 = v[4]))
  }
}
write.csv(out, file.path("results", "causalimpact_level_prior_check.csv"), row.names = FALSE)
