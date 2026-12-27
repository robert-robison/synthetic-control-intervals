# GeoLift itself, not an emulation of it.
#
# Earlier we drove augsynth directly with what we believed were GeoLift's
# settings. Reading GeoLift::GeoLift shows two of them were wrong:
# conformal_type defaults to "iid" (we used "block") and fixed_effects defaults
# to TRUE (we passed none). This runs the real wrapper on the same windows so
# the row can be labelled "as shipped".
#
# Only alpha is moved off its default, 0.1 -> 0.05, to match every other arm.
#
#   Rscript scripts/r/run_geolift.R favorita 100

# Chunking for parallel runs: set REP_FROM / REP_TO (replicate ids, [from, to))
# and the output goes to <stem>.part<from>-<to>.csv; scripts/merge_parts.py
# stitches the parts together. Each replicate seeds R's RNG from its own id, so
# a replicate's result does not depend on how the run was split.

suppressWarnings(suppressMessages({
  .libPaths(c(file.path(Sys.getenv("HOME"), "R", "library"), .libPaths()))
  library(GeoLift)
}))

args  <- commandArgs(trailingOnly = TRUE)
panel <- if (length(args) >= 1) args[1] else "favorita"
nreps <- if (length(args) >= 2) as.integer(args[2]) else 100L
# GeoLift's own defaults are conformal_type="iid", fixed_effects=TRUE. Both are
# overridable here so each can be isolated.
ctype <- if (length(args) >= 3) args[3] else "iid"
feff  <- if (length(args) >= 4) as.logical(args[4]) else TRUE
tag   <- if (length(args) >= 5) args[5] else ""
ALPHA <- 0.05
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

root <- normalizePath(file.path(dirname(sub("^--file=", "", grep("^--file=",
          commandArgs(trailingOnly = FALSE), value = TRUE)[1])), "..", ".."))
dat  <- read_windows(file.path(root, "results", sprintf("windows_%s.csv", panel)))
xcols <- grep("^x", names(dat), value = TRUE)

out <- data.frame()
reps <- head(sort(unique(dat$rep)), nreps)
if (rep_from >= 0) reps <- reps[reps >= rep_from & reps < rep_to]
for (r in reps) {
  set.seed(20260904L + r)
  d <- dat[dat$rep == r, ]
  # Replicates can have fewer eligible donors than the widest one in the file,
  # which pads them with an all-NA column. Drop it, per replicate.
  xr <- xcols[colSums(is.na(d[, xcols, drop = FALSE])) == 0]
  long <- rbind(
    data.frame(location = "treated", time = d$t + 1L, Y = d$y),
    do.call(rbind, lapply(seq_along(xr), function(i)
      data.frame(location = paste0("donor", i), time = d$t + 1L, Y = d[[xr[i]]]))))

  res <- tryCatch({
    g <- GeoLift(Y_id = "Y", time_id = "time", location_id = "location",
                 data = long, locations = "treated",
                 treatment_start_time = N_PRE + 1L,
                 treatment_end_time   = N_PRE + N_POST,
                 alpha = ALPHA, ConfidenceIntervals = TRUE,
                 conformal_type = ctype, fixed_effects = feff)
    # g$ATT is the per-period gap vector; the scalars live in g$inference.
    inc <- g$inference
    stopifnot(nrow(inc) == 1L)
    data.frame(rep    = r,
               att    = as.numeric(inc$ATT),
               lift   = as.numeric(inc$Perc.Lift),
               pvalue = as.numeric(inc$pvalue),
               lower  = as.numeric(inc$Lower.Conf.Int),
               upper  = as.numeric(inc$Upper.Conf.Int),
               width  = as.numeric(inc$Upper.Conf.Int - inc$Lower.Conf.Int),
               stringsAsFactors = FALSE)
  }, error = function(e) {
    cat("  rep", r, "failed:", conditionMessage(e), "\n")
    data.frame(rep = r, att = NA_real_, lift = NA_real_, pvalue = NA_real_,
               lower = NA_real_, upper = NA_real_, width = NA_real_)
  })
  out <- rbind(out, res)
}

dest <- part_of(file.path(root, "results",
                  sprintf("geolift_%s%s.csv", panel, tag)))
write.csv(out, dest, row.names = FALSE)
ok <- !is.na(out$pvalue)
w  <- out$width[!is.na(out$width)]
cat(sprintf("%-9s ctype=%-6s fe=%-5s n=%d  FPR=%5.1f%%  width=%.4f  (%% lift: %.1f%%)\n",
            panel, ctype, feff, sum(ok), 100 * mean(out$pvalue[ok] < ALPHA),
            mean(w), 100 * (exp(mean(w) / 2) - 1)))
