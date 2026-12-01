# step 7c - post-hoc and exploratory analyses, NOT in the registered plan
#
# added after an external review of the draft (30 november 2026). each answers a
# question a reader is likely to ask; none changes a registered result, and the
# article labels all of them post-hoc or exploratory.
#
#   1  summed risk (bonneville et al. 2024): separate fine-gray models per cause
#      can predict cumulative incidences that add up to more than 1. a fine-gray
#      model for other deaths is fitted with the same folds (imputation 1), and the
#      three predicted risks are added per person.
#   2  uncertainty of calibration:
#      o/e   95% ci for every model, cause and horizon. per imputation, the se of
#            log(o/e) comes from a bootstrap of participants (the observed
#            aalen-johansen risk and the mean prediction recomputed on each
#            resample); the 10 imputations are combined with rubin's rules.
#      ici   bootstrap of participants on imputation 1 at 10 years: the calibration
#            model (austin et al. 2022, the same code as step 5) is refitted on
#            every resample. the same resamples are used for every model, so the
#            difference in ici from fine-gray gets a paired 95% ci. a single ici
#            gets no interval, because its upward bias is as large as the ici
#            itself for well-calibrated models (see part 2b)
#   3  deephit ensemble: the 10 training seeds on imputation 1 (step 4, run
#      "seeds") averaged per person, scored like step 5 and compared with the
#      regression models on the same imputation. a single network is the
#      registered model; the ensemble asks whether deephit lost only because one
#      training run is noisy. the registered fits are used as they are (seed 3,
#      fold 3 is one of the 2 degenerate fits); if the post-hoc refit of that fit
#      exists (04 --part refit_degenerate), the ensemble is also given with it.
#
# usage (from the project folder):
#   Rscript scripts/07c_exploratory.R                      all parts
#   Rscript scripts/07c_exploratory.R --only summed,ensemble
#   Rscript scripts/07c_exploratory.R --b-ici 200 --cores 4
# options: --only (summed, oe, ici, ensemble), --b-oe (500), --b-ici (200),
#          --ici-times (120; e.g. 60,120), --cores (all but one)
# runtime: summed ~5 min, oe ~5 min, ensemble ~5 min; ici ~10 calibration fits of
# ~3 s per resample, so 200 resamples take ~100 cpu-minutes (split over --cores)
#
# reads   data/nhanes_v2_imputed_stacked.csv, data/v2_cv_folds.csv,
#         data/v2_03_oof/, data/v2_04_deephit_km/ (and _refit/ if present)
# writes  data/v2_07c_exploratory/: summed_risk.csv, oe_ci.csv, ici_diff.csv,
#         ici_boot.csv, ensemble.csv, ensemble_contrasts.csv, v2_07c_report.txt

suppressPackageStartupMessages({
  library(survival); library(splines); library(prodlim); library(riskRegression)
  library(data.table); library(readr); library(parallel)
})

find_root <- function() {
  cands <- character()
  f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
  if (length(f) == 1) cands <- c(cands, dirname(dirname(normalizePath(f))))
  of <- tryCatch(sys.frame(1)$ofile, error = function(e) NULL)
  if (!is.null(of)) cands <- c(cands, dirname(dirname(normalizePath(of))))
  if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {
    p <- tryCatch(rstudioapi::getSourceEditorContext()$path, error = function(e) "")
    if (nzchar(p)) cands <- c(cands, dirname(dirname(normalizePath(p))))
  }
  cands <- c(cands, getwd(), dirname(getwd()))
  for (r in cands) if (file.exists(file.path(r, "scripts", "01_prepare.py"))) return(normalizePath(r))
  stop("can't find the project folder (the one with scripts/ and data/). ",
       "start R in that folder, or setwd() to it first")
}
args <- commandArgs(trailingOnly = TRUE)
argval <- function(flag, default) if (flag %in% args) args[which(args == flag) + 1] else default
root   <- argval("--root", if ("--root" %in% args) NULL else find_root())
only   <- strsplit(argval("--only", "summed,oe,ici,ensemble"), ",")[[1]]
B_OE   <- as.integer(argval("--b-oe", "500"))
B_ICI  <- as.integer(argval("--b-ici", "200"))
ICI_T  <- as.numeric(strsplit(argval("--ici-times", "120"), ",")[[1]])
CORES  <- as.integer(argval("--cores", max(1, detectCores() - 1)))
v2_dir <- file.path(root, "data")
dh_dir <- file.path(v2_dir, "v2_04_deephit_km")
out_dir <- file.path(v2_dir, "v2_07c_exploratory")
dir.create(out_dir, showWarnings = FALSE)

report <- character()
say <- function(...) { m <- paste0(...); cat(m, "\n"); report <<- c(report, m) }
say("07c_exploratory (post-hoc / exploratory, not registered) | ", format(Sys.time(), "%Y-%m-%d %H:%M"))
say("parts: ", paste(only, collapse = ", "))

CAUSES <- c(cv = 1, cancer = 2)
TIMES  <- c(60, 120)
MODELS <- c("agesex", "fg", "fg_spline", "csc", "deephit")
THR    <- c(IPA = 0.01, AUC = 0.01)

# helpers from the registered scripts, so nothing is re-implemented:
# fit_fg / predict_fg / spline_term / set_evf from step 3, calibrate from step 5
src3 <- readLines(file.path(root, "scripts", "03_regression.R"))
eval(parse(text = src3[grep("^# --- model helpers", src3):(grep("^# --- 1. pipeline", src3) - 1)]))
src5 <- readLines(file.path(root, "scripts", "05_evaluate.R"))
a <- grep("^# --- calibration", src5); b <- grep("^calibrate <- function", src5)
# (in its own environment: step 5 has its own one-horizon H0_at, which must not
# replace the one step 3's predict_fg uses)
env5 <- new.env()
eval(parse(text = src5[a:(b + which(src5[(b + 1):length(src5)] == "}")[1])]), envir = env5)
calibrate <- env5$calibrate

cont <- c("age", "poverty_ratio", "bmi", "systolic_bp", "diastolic_bp", "hba1c",
          "total_cholesterol", "hdl_cholesterol", "serum_creatinine", "serum_glucose")
preds <- c(cont, "sex", "alcohol_past_year", "hypertension", "chd", "stroke",
           "race_ethnicity", "education", "smoking_status", "diabetes")
spline_vars <- c("age", "systolic_bp", "bmi", "hba1c", "serum_creatinine", "serum_glucose")


# --- data ---------------------------------------------------------------------
stacked <- as.data.frame(fread(file.path(v2_dir, "nhanes_v2_imputed_stacked.csv")))
stacked <- stacked[stacked$.imp %in% 1:10, ]
stacked$race_ethnicity <- factor(stacked$race_ethnicity,
  levels = c("NH White", "Mexican American", "Other Hispanic", "NH Black", "Other/Multi"))
stacked$education <- factor(stacked$education,
  levels = c("College+", "Some college", "High school/GED", "Less than HS"))
stacked$smoking_status <- factor(stacked$smoking_status, levels = c("Never", "Former", "Current"))
stacked$diabetes <- factor(stacked$diabetes, levels = c("No", "Borderline", "Yes"))
base <- stacked[stacked$.imp == 1, ]
folds <- read_csv(file.path(v2_dir, "v2_cv_folds.csv"), show_col_types = FALSE)
stopifnot(nrow(base) == nrow(folds), all(base$SEQN == folds$SEQN))
base$fold <- folds$fold
base <- set_evf(base)

load_preds <- function(m) {
  reg <- fread(file.path(v2_dir, "v2_03_oof", sprintf("oof_imp%02d.csv", m)))
  dh  <- fread(file.path(dh_dir, sprintf("oof_imp%02d.csv", m)))
  p <- merge(reg, dh[, !c("imp", "fold")], by = "SEQN")
  p <- as.data.frame(p[match(base$SEQN, p$SEQN)])
  stopifnot(all(p$SEQN == base$SEQN), !anyNA(p))
  p
}
pcol <- function(model, cause, t) paste0(model, "_", cause, "_", t)
aj_at <- function(d) {   # observed cumulative incidence, both causes, both horizons
  f <- prodlim(Hist(followup_months, event) ~ 1, data = d)
  unlist(lapply(CAUSES, function(k) as.numeric(predict(f, times = TIMES, cause = k))))
}   # order: cv_60, cv_120, cancer_60, cancer_120
aj_names <- c("cv_60", "cv_120", "cancer_60", "cancer_120")
p1 <- load_preds(1)


# --- 1. summed risk -----------------------------------------------------------
if ("summed" %in% only) {
  say("\n--- 1. summed risk of the separate fine-gray models (imputation 1) ---")
  other <- matrix(NA_real_, nrow(base), 4,
                  dimnames = list(NULL, c("fg_60", "fg_120", "fg_spline_60", "fg_spline_120")))
  for (k in 1:5) {
    tr <- base[base$fold != k, ]; te <- base[base$fold == k, ]
    rhs <- list(fg = paste(preds, collapse = " + "),
                fg_spline = paste(c(sapply(spline_vars, spline_term, train = tr),
                                    setdiff(preds, spline_vars)), collapse = " + "))
    for (mod in names(rhs)) {
      fit <- fit_fg(tr, rhs[[mod]], 3, preds)
      if (is.null(fit)) stop("fine-gray for other deaths did not converge, fold ", k, " ", mod)
      other[base$fold == k, paste0(mod, "_", TIMES)] <- predict_fg(fit, te, TIMES)
    }
    cat("  fold", k, "done\n")
  }
  sr <- list()
  for (mod in c("fg", "fg_spline")) for (t in TIMES) {
    s <- p1[[pcol(mod, "cv", t)]] + p1[[pcol(mod, "cancer", t)]] + other[, paste0(mod, "_", t)]
    sr[[length(sr) + 1]] <- data.frame(model = mod, time = t, n = length(s),
      mean_sum = mean(s), p99_sum = quantile(s, 0.99, names = FALSE), max_sum = max(s),
      n_over_1 = sum(s > 1), pct_over_1 = 100 * mean(s > 1),
      n_over_0.5 = sum(s > 0.5), mean_other = mean(other[, paste0(mod, "_", t)]))
  }
  sr <- do.call(rbind, sr)
  write_csv(sr, file.path(out_dir, "summed_risk.csv"))
  for (i in seq_len(nrow(sr))) with(sr[i, ], say(sprintf(
    "  %-9s %3d m: sum of the 3 cifs mean %.3f, 99th pct %.3f, max %.3f; above 1: %d of %d (%.2f%%)",
    model, time, mean_sum, p99_sum, max_sum, n_over_1, n, pct_over_1)))
}


# --- 2a. o/e with confidence intervals (all imputations, rubin) -------------------
if ("oe" %in% only) {
  say("\n--- 2a. o/e: bootstrap se per imputation (", B_OE, " resamples), rubin's rules over 10 imputations ---")
  set.seed(2024)
  idx <- replicate(B_OE, sample.int(nrow(base), replace = TRUE), simplify = FALSE)
  d0 <- base[, c("followup_months", "event")]
  O  <- setNames(aj_at(d0), aj_names)
  Ob <- t(vapply(idx, function(i) aj_at(d0[i, ]), numeric(4))); colnames(Ob) <- aj_names
  rows <- list()
  for (m in 1:10) {
    p <- if (m == 1) p1 else load_preds(m)
    for (mod in MODELS) for (cn in names(CAUSES)) for (t in TIMES) {
      x <- p[[pcol(mod, cn, t)]]; key <- paste0(cn, "_", t)
      Eb <- vapply(idx, function(i) mean(x[i]), numeric(1))
      rows[[length(rows) + 1]] <- data.frame(imp = m, model = mod, cause = cn, time = t,
        observed = O[[key]], expected = mean(x), logOE = log(O[[key]] / mean(x)),
        se = sd(log(Ob[, key] / Eb)))
    }
    cat("  imputation", m, "done\n")
  }
  rows <- do.call(rbind, rows)
  oe <- do.call(rbind, lapply(split(rows, list(rows$model, rows$cause, rows$time), drop = TRUE), function(g) {
    M <- nrow(g); Q <- mean(g$logOE); U <- mean(g$se^2); Bv <- var(g$logOE)
    Tv <- U + (1 + 1 / M) * Bv
    data.frame(model = g$model[1], cause = g$cause[1], time = g$time[1],
               OE_registered = mean(g$observed) / mean(g$expected),   # as in step 5
               OE = exp(Q), lower = exp(Q - 1.96 * sqrt(Tv)), upper = exp(Q + 1.96 * sqrt(Tv)),
               se_within = sqrt(U), sd_between = sqrt(Bv))
  }))
  oe <- oe[order(oe$cause, oe$time, match(oe$model, MODELS)), ]
  write_csv(oe, file.path(out_dir, "oe_ci.csv"))
  for (i in seq_len(nrow(oe))) with(oe[i, ], say(sprintf(
    "  %-6s %3d m %-9s O/E %.2f (95%% CI %.2f to %.2f)%s", cause, time, model, OE, lower, upper,
    if (lower > 1 || upper < 1) "  excludes 1" else "")))
}


# --- 2b. ici with confidence intervals (imputation 1, paired bootstrap) -----------
if ("ici" %in% only) {
  say("\n--- 2b. ici: paired bootstrap on imputation 1 (", B_ICI, " resamples, horizons ",
      paste(ICI_T, collapse = ", "), " months, ", CORES, " cores) ---")
  d0 <- base[, c("followup_months", "event")]
  one_ici <- function(i) {
    out <- c()
    for (t in ICI_T) for (cn in names(CAUSES)) for (mod in MODELS) {
      r <- calibrate(p1[[pcol(mod, cn, t)]][i], d0$followup_months[i], d0$event[i], CAUSES[[cn]], t)
      out[paste(mod, cn, t, sep = "|")] <- if (is.null(r)) NA_real_ else r$summary$ICI
    }
    out
  }
  full <- one_ici(seq_len(nrow(d0)))
  set.seed(2025)
  idx <- replicate(B_ICI, sample.int(nrow(d0), replace = TRUE), simplify = FALSE)
  t0 <- Sys.time()
  if (CORES > 1) {
    cl <- makeCluster(CORES)
    clusterEvalQ(cl, suppressPackageStartupMessages({library(survival); library(splines)}))
    clusterExport(cl, c("calibrate", "p1", "d0", "pcol", "CAUSES", "MODELS", "ICI_T", "one_ici"),
                  envir = environment())
    boot <- parLapply(cl, idx, one_ici)
    stopCluster(cl)
  } else boot <- lapply(idx, one_ici)
  boot <- do.call(rbind, boot)
  say("  bootstrap took ", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), " min")
  write_csv(as.data.frame(boot), file.path(out_dir, "ici_boot.csv"))
  # the ici is an average of absolute errors, so it is biased upwards, and a
  # resample (with repeated people) gives a noisier calibration curve and a
  # larger ici than the full sample. for well-calibrated models that bias is as
  # large as the ici itself, and no bootstrap interval for a single ici can be
  # trusted near its boundary at 0. so only the bias is reported per model, and
  # intervals are given for paired differences between models (model minus
  # fine-gray, same resamples), where the bias largely cancels: basic
  # (reverse-percentile) bootstrap, [2 d - q97.5, 2 d - q2.5]
  ic <- list()
  for (key in names(full)) {
    pt <- strsplit(key, "|", fixed = TRUE)[[1]]
    ref <- paste("fg", pt[2], pt[3], sep = "|")
    d <- full[[key]] - full[[ref]]
    q <- quantile(boot[, key] - boot[, ref], c(0.025, 0.975), na.rm = TRUE, names = FALSE)
    ic[[key]] <- data.frame(model = pt[1], cause = pt[2], time = as.numeric(pt[3]),
      ICI = 100 * full[[key]], bootstrap_bias = 100 * (mean(boot[, key], na.rm = TRUE) - full[[key]]),
      diff_vs_fg = 100 * d, diff_lower = 100 * (2 * d - q[2]), diff_upper = 100 * (2 * d - q[1]),
      n_failed = sum(is.na(boot[, key])))
  }
  ic <- do.call(rbind, ic)
  write_csv(ic, file.path(out_dir, "ici_diff.csv"))
  say("  ICI in percentage points (x100), imputation 1. difference = model minus fine-gray, with a basic")
  say("  bootstrap 95% CI from the same resamples (no interval for a single ICI: see the comment in the code)")
  for (i in seq_len(nrow(ic))) with(ic[i, ], say(sprintf(
    "  %-6s %3d m %-9s ICI %.2f (bootstrap bias %+.2f)   vs fine-gray %+.2f (%.2f to %.2f)",
    cause, time, model, ICI, bootstrap_bias, diff_vs_fg, diff_lower, diff_upper)))
}


# --- 3. deephit ensemble of the 10 seeds (imputation 1) ------------------------------
if ("ensemble" %in% only) {
  say("\n--- 3. deephit: mean of the 10 training seeds (imputation 1), exploratory ---")
  dcols <- c("deephit_cv_60", "deephit_cv_120", "deephit_cancer_60", "deephit_cancer_120")
  read_seed <- function(dir, s) {
    x <- as.data.frame(fread(file.path(dir, "seeds", sprintf("oof_seed%02d.csv", s))))
    x <- x[match(base$SEQN, x$SEQN), ]
    stopifnot(all(x$SEQN == base$SEQN))
    x[, dcols]
  }
  seeds <- lapply(1:10, function(s) read_seed(dh_dir, s))
  ens <- Reduce(`+`, seeds) / length(seeds)
  # seed 1 is the registered fit on imputation 1
  stopifnot(isTRUE(all.equal(seeds[[1]]$deephit_cv_120, p1$deephit_cv_120)))
  variants <- list(ensemble = ens)
  refit_dir <- paste0(dh_dir, "_refit")
  if (file.exists(file.path(refit_dir, "seeds", "oof_seed03.csv"))) {
    sr <- seeds; sr[[3]] <- read_seed(refit_dir, 3)
    variants$ensemble_refit <- Reduce(`+`, sr) / length(sr)
  }
  d0 <- base[, c("followup_months", "event")]
  res <- list(); con <- list()
  for (cn in names(CAUSES)) for (t in TIMES) {
    pr <- list(fg = p1[[pcol("fg", cn, t)]], fg_spline = p1[[pcol("fg_spline", cn, t)]],
               csc = p1[[pcol("csc", cn, t)]], deephit = p1[[pcol("deephit", cn, t)]])
    for (v in names(variants)) pr[[paste0("deephit_", v)]] <- variants[[v]][[paste0("deephit_", cn, "_", t)]]
    s <- Score(pr, formula = Hist(followup_months, event) ~ 1, data = d0, times = t,
               cause = CAUSES[[cn]], metrics = c("auc", "brier"), summary = "ipa",
               null.model = TRUE, contrasts = TRUE, se.fit = TRUE, conf.int = TRUE,
               cens.model = "km", conservative = TRUE, progress.bar = NULL)
    bs <- as.data.frame(s$Brier$score); au <- as.data.frame(s$AUC$score)
    bnull <- bs$Brier[bs$model == "Null model"]
    # single seeds, for the mean and spread of one network
    one <- vapply(seeds, function(x) {
      ss <- Score(list(d = x[[paste0("deephit_", cn, "_", t)]]), formula = Hist(followup_months, event) ~ 1,
                  data = d0, times = t, cause = CAUSES[[cn]], metrics = "brier", summary = "ipa",
                  null.model = TRUE, contrasts = FALSE, se.fit = FALSE, cens.model = "km", progress.bar = NULL)
      b <- as.data.frame(ss$Brier$score); b$IPA[b$model == "d"]
    }, numeric(1))
    for (mod in names(pr)) {
      cal <- calibrate(pr[[mod]], d0$followup_months, d0$event, CAUSES[[cn]], t)
      res[[length(res) + 1]] <- data.frame(cause = cn, time = t, model = mod,
        IPA = 100 * bs$IPA[bs$model == mod], AUC = au$AUC[au$model == mod],
        OE = aj_at(d0)[[match(paste0(cn, "_", t), aj_names)]] / mean(pr[[mod]]),
        ICI = if (is.null(cal)) NA else 100 * cal$summary$ICI,
        single_seed_IPA_mean = if (mod == "deephit") 100 * mean(one) else NA,
        single_seed_IPA_sd = if (mod == "deephit") 100 * sd(one) else NA)
    }
    bc <- as.data.frame(s$Brier$contrasts); ac <- as.data.frame(s$AUC$contrasts)
    for (mod in grep("^deephit", names(pr), value = TRUE)) for (ref in c("fg", "fg_spline", "csc")) {
      r <- bc[bc$model == mod & bc$reference == ref, ]
      if (!nrow(r)) { r <- bc[bc$model == ref & bc$reference == mod, ]; sgn <- -1 } else sgn <- 1
      ra <- ac[ac$model == mod & ac$reference == ref, ]
      if (!nrow(ra)) { ra <- ac[ac$model == ref & ac$reference == mod, ]; sga <- -1 } else sga <- 1
      d_ipa <- if (sgn == 1) -c(r$delta.Brier, r$upper, r$lower) / bnull else c(r$delta.Brier, r$lower, r$upper) / bnull
      d_auc <- if (sga == 1) c(ra$delta.AUC, ra$lower, ra$upper) else -c(ra$delta.AUC, ra$upper, ra$lower)
      cls <- function(e, lo, hi, th) {
        if (lo > th || hi < -th) "meaningful" else if (lo < -th || hi > th) "inconclusive"
        else if (lo > 0 || hi < 0) "detectable but negligible" else "no relevant difference"
      }
      con[[length(con) + 1]] <- data.frame(cause = cn, time = t, model = mod, reference = ref,
        metric = c("IPA", "AUC"), diff = c(100 * d_ipa[1], d_auc[1]),
        lower = c(100 * d_ipa[2], d_auc[2]), upper = c(100 * d_ipa[3], d_auc[3]),
        class = c(cls(d_ipa[1], d_ipa[2], d_ipa[3], THR[["IPA"]]), cls(d_auc[1], d_auc[2], d_auc[3], THR[["AUC"]])))
    }
    cat("  ", cn, t, "done\n")
  }
  res <- do.call(rbind, res); con <- do.call(rbind, con)
  write_csv(res, file.path(out_dir, "ensemble.csv"))
  write_csv(con, file.path(out_dir, "ensemble_contrasts.csv"))
  say("  IPA and differences in points; AUC differences x1; one imputation, so no rubin pooling")
  for (i in seq_len(nrow(res))) with(res[i, ], say(sprintf(
    "  %-6s %3d m %-24s IPA %5.2f  AUC %.3f  O/E %.2f  ICI %.2f%s", cause, time, model, IPA, AUC, OE, ICI,
    if (!is.na(single_seed_IPA_mean)) sprintf("   (single seeds: IPA mean %.2f, sd %.2f)", single_seed_IPA_mean, single_seed_IPA_sd) else "")))
  for (i in which(con$reference == "fg")) with(con[i, ], say(sprintf(
    "  %-6s %3d m %-24s vs fg  %s %+.3f (%.3f to %.3f)  %s", cause, time, model, metric, diff, lower, upper, class)))
}

writeLines(report, file.path(out_dir, "v2_07c_report.txt"))
say("\nwrote ", out_dir)
