#!/usr/bin/env Rscript
# Run the actual CausalImpact package on the exported placebo windows.
#
# The windows come from scripts/export_windows.py and reproduce our Python
# harness replicate-for-replicate (verified to 1e-12 on the NNLS ATT), so this
# is a head-to-head on identical data rather than a separate study.
#
#   Rscript scripts/r/run_causalimpact.R favorita 100 0.01
#
# Third argument is prior.level.sd; pass "auto" to let bsts choose it.

# Chunking for parallel runs: set REP_FROM / REP_TO (replicate ids, [from, to))
# and the output goes to <stem>.part<from>-<to>.csv; scripts/merge_parts.py
# stitches the parts together. Each replicate seeds R's RNG from its own id, so
# a replicate's result does not depend on how the run was split.

suppressMessages({
  lib <- file.path(Sys.getenv("HOME"), "R", "library")
  .libPaths(c(lib, .libPaths()))
  library(CausalImpact)
})

args   <- commandArgs(trailingOnly = TRUE)
panel  <- if (length(args) >= 1) args[1] else "favorita"
nreps  <- if (length(args) >= 2) as.integer(args[2]) else 100L
pls_in <- if (length(args) >= 3) args[3] else "0.01"
niter  <- if (length(args) >= 4) as.integer(args[4]) else 1000L

root <- normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=",
          commandArgs(trailingOnly = FALSE), value = TRUE)[1])), "..", ".."))

N_PRE  <- as.integer(Sys.getenv("N_PRE", "180"))
N_POST <- as.integer(Sys.getenv("N_POST", "28"))
rep_from <- as.integer(Sys.getenv("REP_FROM", "-1"))
rep_to   <- as.integer(Sys.getenv("REP_TO", "-1"))
part_of  <- function(path) if (rep_from < 0) path else
  sub("[.]csv$", sprintf(".part%d-%d.csv", rep_from, rep_to), path)
# Window files reach ~400 MB with 200 donors. Read with data.table, and when
# running a chunk let awk keep only that chunk's replicates.
read_windows <- function(path) {
  if (rep_from < 0) return(as.data.frame(data.table::fread(path)))
  cmd <- sprintf("awk -F, 'NR==1 || ($1>=%d && $1<%d)' %s", rep_from, rep_to, shQuote(path))
  as.data.frame(data.table::fread(cmd = cmd))
}
dat  <- read_windows(file.path(root, "results", sprintf("windows_%s.csv", panel)))
model.args <- list(niter = niter, nseasons = 1)
# CAREFUL: `model.args$prior.level.sd <- NULL` does NOT pass NULL -- assigning
# NULL to a list element *removes* it, and CausalImpact's ParseArguments then
# fills in the shipped default of 0.01. That silently made the old "auto" arm a
# second run of the default. Single-bracket list(NULL) does pass NULL -- but
# CausalImpact has no data-driven mode behind it: checked 2026-10-12 on
# favorita rep 0, NULL fits sigma.level = 0.0100, identical to the 0.01
# default. CausalImpact builds SdPrior(prior.level.sd * sd(y), sample.size = 32)
# and the posterior sits on that guess, so "auto" is the default in practice.
# Note also that ConstructModel hard-codes bsts(seed = 1), so the per-replicate
# set.seed below fixes the data handling but not bsts's own sampler stream.
if (pls_in == "auto") {
  model.args["prior.level.sd"] <- list(NULL)
  out_tag <- "null"   # never collide with the historical plsauto files, which
                      # hold default (0.01) runs and back Table 1's default row
} else {
  model.args$prior.level.sd <- as.numeric(pls_in)
  out_tag <- gsub("[.]", "", pls_in)
}
stopifnot("prior.level.sd" %in% names(model.args))
cat(sprintf("  [prior.level.sd = %s]\n",
            if (is.null(model.args$prior.level.sd)) "NULL (optimised by bsts)" else pls_in))

reps <- sort(unique(dat$rep)); reps <- head(reps, nreps)
if (rep_from >= 0) reps <- reps[reps >= rep_from & reps < rep_to]
out  <- data.frame()
for (r in reps) {
  d  <- dat[dat$rep == r, ]
  xs <- d[, grep("^x", names(d)), drop = FALSE]
  # Replicates can have fewer eligible donors than the widest one in the file,
  # which pads them with an all-NA column. Drop it, per replicate.
  xs <- xs[, colSums(is.na(xs)) == 0, drop = FALSE]
  set.seed(20260904L + r)
  z  <- zoo::zoo(cbind(y = d$y, xs), order.by = seq_len(nrow(d)))
  fit <- tryCatch(
    CausalImpact(z, c(1L, N_PRE), c(N_PRE + 1L, N_PRE + N_POST),
                 model.args = model.args, alpha = 0.05),
    error = function(e) NULL)
  if (is.null(fit)) next
  s <- fit$summary["Average", ]
  out <- rbind(out, data.frame(rep = r, att = s$AbsEffect,
                               lo = s$AbsEffect.lower, hi = s$AbsEffect.upper,
                               p = s$p))
}
out$reject <- (out$lo > 0) | (out$hi < 0)
outfile <- part_of(file.path(root, "results",
  sprintf("r_causalimpact_%s_pls%s.csv", panel, out_tag)))
write.csv(out, outfile, row.names = FALSE)
cat(sprintf("%-9s prior.level.sd=%-5s n=%3d  FPR=%5.1f%%  mean CI width=%.4f\n",
            panel, pls_in, nrow(out), 100 * mean(out$reject),
            mean(out$hi - out$lo)))
cat("wrote", outfile, "\n")
