# step 5 - evaluation of all six models, as registered
#
# inputs: out-of-fold predictions from v2_03 (regression models) and v2_04
# (deephit), one file per imputation, plus the 10 deephit seed files.
#
# for each imputation (1-10), cause (cv, cancer) and horizon (60, 120 months),
# on the pooled out-of-fold predictions of all 36,773 adults:
#   - riskRegression::Score: ipcw brier, ipa (scaled brier vs aalen-johansen),
#     time-dependent auc, all paired contrasts with influence-function cis.
#     censoring weights: marginal kaplan-meier (default) or, with --cens cycle,
#     kaplan-meier within nhanes cycle as first registered. deaths from other
#     causes count as non-events.
#   - wolbers et al. (2014) c-index with the same censoring weights
#   - calibration: austin et al. (2022) fine-gray regression of the outcome on
#     a 3-knot spline of cloglog(predicted risk) -> ici, e50, e90, curve points;
#     calibration-in-the-large (mean predicted vs aalen-johansen)
# then:
#   - pools everything over imputations with rubin's rules
#   - ipa differences: brier difference and its ci divided by the null brier
#   - classifies each contrast with the registered thresholds
#     (auc 0.01, ipa 1 percentage point) and writes the h1-h5 verdicts
#   - deephit training noise: sd over the 10 seeds (imputation 1)
#   - subgroups: sex, age group, race/ethnicity (ipa, auc, calibration-in-the-large)
#   - sensitivity: the other censoring model (cycle strata, or marginal km)
# h6 (temporal validation) is in v2_06.
#
# usage (from the project folder):
#   Rscript scripts/05_evaluate.R                  marginal km weights, deephit from v2_04_deephit_km
#   Rscript scripts/05_evaluate.R --cens cycle     the registered cycle-stratified version
#   Rscript scripts/05_evaluate.R --imps 1:2 --no-subgroups      (quick look)
#   Rscript scripts/05_evaluate.R --dh-dir data/v2_04_deephit_km_refit --out v2_05_evaluation_km_refit
#       post-hoc: deephit with the degenerate fits refitted (see 04_deephit.py --part refit_degenerate)
#   Rscript scripts/05_evaluate.R --reg-dir data/v2_11_infold --no-deephit --imps 1:5 --no-subgroups --out v2_05_evaluation_infold
#       post-hoc: the regression models with imputation done inside each fold (see 11_infold_imputation.R)
# --dh-dir takes a path (relative to the project folder or absolute); --out a folder name inside data/
# needs: survival, riskRegression, prodlim, data.table, readr
#
# writes into data/v2_05_evaluation_km/ (data/v2_05_evaluation/ with --cens cycle):
#   performance.csv          every metric per model, cause, horizon (pooled)
#   contrasts.csv            every registered contrast with ci and class
#   hypotheses.csv           h1-h5 verdicts
#   calibration_summary.csv  ici, e50, e90, observed/expected
#   calibration_curves.csv   points for the calibration plots
#   seed_sd.csv              deephit metric sd over seeds
#   subgroups.csv
#   sensitivity_cycle.csv    primary contrasts with the other censoring model
#                            (sensitivity_km.csv when run with --cens cycle)
#   per_imputation.csv       unpooled numbers, for checking
#   v2_05_report.txt

suppressPackageStartupMessages({
  library(survival)
  library(splines)
  library(prodlim)
  library(riskRegression)
  library(data.table)
  library(readr)
})

# --- paths and arguments ----------------------------------------------------
# the project folder is the one that holds scripts/ and data/. look for it next
# to this script (Rscript or source()), in rstudio's open file, then in the
# working directory and its parent, so it works however the script is started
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
root <- find_root()
args <- commandArgs(trailingOnly = TRUE)
argval <- function(flag, default) if (flag %in% args) args[which(args == flag) + 1] else default
imps   <- eval(parse(text = argval("--imps", "1:10")))
root   <- argval("--root", root)
# censoring weights. km (default): marginal kaplan-meier. cycle: kaplan-meier within
# nhanes cycle, as first registered. the cycle version breaks at 10 years: cycles
# from 2011 on are never followed that long, so their survivors get no weight and
# the weights sum to about 47% of n (see "changes after registration")
CENS   <- argval("--cens", "km")
stopifnot(CENS %in% c("km", "cycle"))
dh_dir <- argval("--dh-dir", file.path(root, "data", if (CENS == "km") "v2_04_deephit_km" else "v2_04_deephit"))
if (!grepl("^(/|[A-Za-z]:)", dh_dir)) dh_dir <- file.path(root, dh_dir)
do_subgroups <- !("--no-subgroups" %in% args)
# regression predictions (default: step 3). --reg-dir and --no-deephit are for the
# post-hoc in-fold imputation analysis (step 11), which has no deephit predictions
reg_dir <- argval("--reg-dir", file.path(root, "data", "v2_03_oof"))
if (!grepl("^(/|[A-Za-z]:)", reg_dir)) reg_dir <- file.path(root, reg_dir)
no_dh <- "--no-deephit" %in% args

v2_dir  <- file.path(root, "data")
out_dir <- file.path(v2_dir, argval("--out", if (CENS == "km") "v2_05_evaluation_km" else "v2_05_evaluation"))
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

TIMES  <- c(60, 120)
CAUSES <- c(cv = 1, cancer = 2)
MODELS <- c("agesex", "fg", "fg_spline", "csc", "deephit")   # null = Score's own null model
THR    <- c(AUC = 0.01, IPA = 0.01)                           # registered, absolute

report <- character()
say <- function(...) { msg <- paste0(...); cat(msg, "\n"); report <<- c(report, msg) }
say("v2_05_evaluate | ", format(Sys.time(), "%Y-%m-%d %H:%M"),
    " | imputations ", paste(range(imps), collapse = "-"))

# registered contrasts: name -> (model, reference, metric, hypothesis)
CONTRASTS <- rbind(
  data.frame(h = "H1", model = "deephit",   ref = "fg",        metric = "IPA"),
  data.frame(h = "H2", model = "deephit",   ref = "fg_spline", metric = "IPA"),
  data.frame(h = "H3", model = "deephit",   ref = "fg",        metric = "AUC"),
  data.frame(h = "H3", model = "deephit",   ref = "fg_spline", metric = "AUC"),
  data.frame(h = "H4", model = "fg",        ref = "agesex",    metric = "IPA"),
  data.frame(h = "H4", model = "fg_spline", ref = "agesex",    metric = "IPA"),
  data.frame(h = "H4", model = "csc",       ref = "agesex",    metric = "IPA"),
  data.frame(h = "H4", model = "deephit",   ref = "agesex",    metric = "IPA"),
  data.frame(h = "H5", model = "csc",       ref = "fg",        metric = "IPA"),
  data.frame(h = "H5", model = "csc",       ref = "fg",        metric = "AUC"))
if (no_dh) {
  MODELS <- setdiff(MODELS, "deephit")
  CONTRASTS <- CONTRASTS[CONTRASTS$model != "deephit", ]
}


# --- data -----------------------------------------------------------------
stacked <- fread(file.path(v2_dir, "nhanes_v2_imputed_stacked.csv"))
base <- stacked[.imp == 1, .(SEQN, cycle, followup_months, event, age, sex, race_ethnicity)]
base[, cycle := factor(cycle)]
base[, age_group := cut(age, c(-Inf, 49.999, 64.999, Inf), labels = c("<50", "50-64", "65+"))]
base[, sex := factor(sex, 0:1, c("Female", "Male"))]
rm(stacked)
say("cohort: ", nrow(base), " adults")

load_preds <- function(m) {
  reg <- fread(file.path(reg_dir, sprintf("oof_imp%02d.csv", m)))
  if (no_dh) {
    p <- reg
  } else {
    dh <- fread(file.path(dh_dir, sprintf("oof_imp%02d.csv", m)))
    p <- merge(reg, dh[, !c("imp", "fold")], by = "SEQN")
  }
  p <- p[match(base$SEQN, p$SEQN)]
  stopifnot(identical(p$SEQN, base$SEQN))
  if (anyNA(p)) say("!! imputation ", m, ": missing predictions in ",
                    paste(names(which(colSums(is.na(p)) > 0)), collapse = ", "))
  p
}
pcol <- function(model, cause, t) paste0(model, "_", cause, "_", t)


# --- censoring weights for the c-index (same choice as for Score) ---------
base[, cstrat := if (CENS == "km") factor("all") else cycle]
cens_km <- lapply(split(base, base$cstrat), function(d) {
  f <- survfit(Surv(followup_months, event == 0) ~ 1, data = d)
  list(time = f$time, surv = f$surv)
})
G_at <- function(cyc, t, before = FALSE) {
  out <- numeric(length(t))
  for (cc in unique(as.character(cyc))) {
    k <- cens_km[[cc]]; m <- as.character(cyc) == cc
    i <- findInterval(t[m], k$time, left.open = before)
    out[m] <- ifelse(i == 0, 1, k$surv[pmax(i, 1)])
  }
  out
}
Gm_i <- G_at(base$cstrat, base$followup_months, before = TRUE)   # G(T_i-)

# wolbers et al. (2014) truncated c-index for one cause, ipcw, ties = 1/2
cindex_wolbers <- function(pred, time, event, cause, tau, cyc) {
  idx <- which(event == cause & time <= tau)
  num <- den <- 0
  for (i in idx) {
    A <- time > time[i]
    B <- time <= time[i] & event != 0 & event != cause
    wA <- 1 / (Gm_i[i] * G_at(cyc[A], rep(time[i], sum(A))))
    wA[!is.finite(wA)] <- 0
    wB <- 1 / (Gm_i[i] * Gm_i[B])
    q <- (pred[i] > pred) + 0.5 * (pred[i] == pred)
    num <- num + sum(wA * q[A]) + sum(wB * q[B])
    den <- den + sum(wA) + sum(wB)
  }
  num / den
}


# --- calibration (austin et al. 2022) --------------------------------------
H0_at <- function(fit, t) {
  bh <- basehaz(fit, centered = FALSE)
  i <- which(bh$time <= t); if (length(i)) bh$hazard[max(i)] else 0
}
calibrate <- function(pred, time, event, cause, t) {
  p <- pmin(pmax(pred, 1e-6), 1 - 1e-6)
  d <- data.frame(time = time, evf = factor(event, 0:3, c("censor", "cv", "cancer", "other")),
                  cll = log(-log(1 - p)))
  k <- quantile(d$cll, c(0.1, 0.5, 0.9), names = FALSE)
  if (length(unique(k)) < 3) return(NULL)
  fgd <- finegray(Surv(time, evf) ~ cll, data = d, etype = levels(d$evf)[cause + 1])
  fit <- tryCatch(coxph(Surv(fgstart, fgstop, fgstatus) ~
                          ns(cll, knots = k[2], Boundary.knots = k[c(1, 3)]),
                        data = fgd, weights = fgwt, model = TRUE), error = function(e) NULL)
  if (is.null(fit)) return(NULL)
  tt <- delete.response(terms(fit))
  mm <- model.matrix(tt, model.frame(tt, d))
  lp <- drop(mm[, names(coef(fit)), drop = FALSE] %*% coef(fit))
  obs <- 1 - exp(-H0_at(fit, t) * exp(lp))
  err <- abs(p - obs)
  grid <- quantile(p, seq(0.01, 0.99, 0.01), names = FALSE)
  gi <- vapply(grid, function(g) which.min(abs(p - g)), integer(1))
  list(summary = data.frame(ICI = mean(err), E50 = median(err), E90 = quantile(err, 0.9, names = FALSE)),
       curve = data.frame(pct = 1:99, predicted = p[gi], observed = obs[gi]))
}


# --- one imputation ---------------------------------------------------------
score_one <- function(p, d, cause_name, t, cens_formula, contrasts = TRUE,
                      cens_model = if (length(all.vars(cens_formula)) > 2) "cox" else "km") {
  preds <- setNames(lapply(MODELS, function(m) p[[pcol(m, cause_name, t)]]), MODELS)
  Score(preds, formula = cens_formula, data = d, times = t, cause = CAUSES[[cause_name]],
        metrics = c("auc", "brier"), summary = "ipa", null.model = TRUE,
        contrasts = contrasts, se.fit = TRUE, conf.int = TRUE, cens.model = cens_model,
        conservative = TRUE,   # ignores the censoring-model variance; the full version needs n x n memory
        progress.bar = NULL)
}
f_strat <- Hist(followup_months, event) ~ strat(cycle)
f_km    <- Hist(followup_months, event) ~ 1
f_main  <- if (CENS == "km") f_km else f_strat     # main analysis
f_other <- if (CENS == "km") f_strat else f_km     # the other one, as a sensitivity check
say("censoring weights: ", CENS, if (CENS == "km") " (marginal kaplan-meier)" else " (kaplan-meier within cycle)")

per_imp <- list(); contr <- list(); calib <- list(); curves <- list(); sens <- list()
for (m in imps) {
  t0 <- Sys.time()
  p <- load_preds(m)
  d <- data.frame(base)
  for (cn in names(CAUSES)) for (t in TIMES) {
    s <- score_one(p, d, cn, t, f_main)
    b <- as.data.frame(s$Brier$score); a <- as.data.frame(s$AUC$score)
    bnull <- b$Brier[b$model == "Null model"]
    # se of ipa from the paired contrast with the null model (the two brier scores
    # are strongly correlated, so se(brier) / null brier overstates it)
    bvn <- as.data.frame(s$Brier$contrasts); bvn <- bvn[bvn$reference == "Null model", ]
    for (mod in MODELS) {
      per_imp[[length(per_imp) + 1]] <- data.frame(
        imp = m, cause = cn, time = t, model = mod,
        metric = c("Brier", "IPA", "AUC", "Cindex"),
        est = c(b$Brier[b$model == mod], b$IPA[b$model == mod], a$AUC[a$model == mod],
                cindex_wolbers(p[[pcol(mod, cn, t)]], d$followup_months, d$event,
                               CAUSES[[cn]], t, d$cstrat)),
        se = c(b$se[b$model == mod], bvn$se[bvn$model == mod] / bnull, a$se[a$model == mod], NA))
    }
    # contrasts: delta = model - reference. ipa difference = -delta brier / null brier
    bc <- as.data.frame(s$Brier$contrasts); ac <- as.data.frame(s$AUC$contrasts)
    get_delta <- function(tab, col, mod, ref) {
      r <- tab[tab$model == mod & tab$reference == ref, ]
      if (nrow(r)) return(c(r[[col]], r$se))
      r <- tab[tab$model == ref & tab$reference == mod, ]
      c(-r[[col]], r$se)
    }
    for (i in seq_len(nrow(CONTRASTS))) {
      cc <- CONTRASTS[i, ]
      if (cc$metric == "AUC") {
        x <- get_delta(ac, "delta.AUC", cc$model, cc$ref); est <- x[1]; se <- x[2]
      } else {
        x <- get_delta(bc, "delta.Brier", cc$model, cc$ref); est <- -x[1] / bnull; se <- x[2] / bnull
      }
      contr[[length(contr) + 1]] <- data.frame(imp = m, cause = cn, time = t, h = cc$h,
        model = cc$model, ref = cc$ref, metric = cc$metric, est = est, se = se)
    }
    # calibration
    for (mod in MODELS) {
      cal <- calibrate(p[[pcol(mod, cn, t)]], d$followup_months, d$event, CAUSES[[cn]], t)
      aj <- prodlim(Hist(followup_months, event) ~ 1, data = d)
      obs_aj <- as.numeric(predict(aj, times = t, cause = CAUSES[[cn]]))
      mp <- mean(p[[pcol(mod, cn, t)]])
      calib[[length(calib) + 1]] <- data.frame(imp = m, cause = cn, time = t, model = mod,
        if (is.null(cal)) data.frame(ICI = NA, E50 = NA, E90 = NA) else cal$summary,
        mean_pred = mp, observed_AJ = obs_aj, OE = obs_aj / mp)
      if (!is.null(cal)) curves[[length(curves) + 1]] <-
        data.frame(imp = m, cause = cn, time = t, model = mod, cal$curve)
    }
    # sensitivity: the other censoring model, primary horizon only
    if (t == 120) {
      s2 <- score_one(p, d, cn, t, f_other)
      bc2 <- as.data.frame(s2$Brier$contrasts); ac2 <- as.data.frame(s2$AUC$contrasts)
      bn2 <- s2$Brier$score$Brier[s2$Brier$score$model == "Null model"]
      for (i in seq_len(nrow(CONTRASTS))) {
        cc <- CONTRASTS[i, ]
        x <- if (cc$metric == "AUC") get_delta(ac2, "delta.AUC", cc$model, cc$ref)
             else get_delta(bc2, "delta.Brier", cc$model, cc$ref)
        if (cc$metric == "IPA") x <- c(-x[1], x[2]) / bn2
        sens[[length(sens) + 1]] <- data.frame(imp = m, cause = cn, time = t, h = cc$h,
          model = cc$model, ref = cc$ref, metric = cc$metric, est = x[1], se = x[2])
      }
    }
  }
  say(sprintf("imputation %d: %.1f min", m, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
}
per_imp <- do.call(rbind, per_imp); contr <- do.call(rbind, contr)
calib <- do.call(rbind, calib); curves <- do.call(rbind, curves); sens <- do.call(rbind, sens)
write_csv(per_imp, file.path(out_dir, "per_imputation.csv"))


# --- pooling (rubin's rules) and classification -----------------------------
rubin <- function(est, se) {
  M <- length(est); qbar <- mean(est)
  if (all(is.na(se))) return(c(est = qbar, se = NA, lower = NA, upper = NA, sd_between = sd(est)))
  tv <- mean(se^2) + (1 + 1 / M) * ifelse(M > 1, var(est), 0)
  c(est = qbar, se = sqrt(tv), lower = qbar - 1.96 * sqrt(tv), upper = qbar + 1.96 * sqrt(tv),
    sd_between = ifelse(M > 1, sd(est), NA))
}
pool_by <- function(df, keys) {
  g <- split(df, df[keys], drop = TRUE)
  do.call(rbind, lapply(g, function(x) cbind(x[1, keys, drop = FALSE], t(rubin(x$est, x$se)))))
}
classify <- function(lo, hi, thr) {
  ifelse(lo > thr | hi < -thr, ifelse(lo > 0, "meaningful (favours model)", "meaningful (favours reference)"),
  ifelse(lo < -thr | hi > thr, "inconclusive",
  ifelse(lo > 0 | hi < 0, "detectable but negligible", "no relevant difference")))
}

perf <- pool_by(per_imp, c("model", "cause", "time", "metric"))
write_csv(perf, file.path(out_dir, "performance.csv"))

con <- pool_by(contr, c("h", "model", "ref", "metric", "cause", "time"))
con$threshold <- THR[con$metric]
con$class <- classify(con$lower, con$upper, con$threshold)

# deephit seed sd (imputation 1, same evaluation as above, deephit only)
seed_files <- if (no_dh) character() else
  list.files(file.path(dh_dir, "seeds"), pattern = "^oof_seed\\d+\\.csv$", full.names = TRUE)
seed_sd <- NULL
if (length(seed_files)) {
  ss <- list()
  for (f in seed_files) {
    sp <- fread(f); sp <- sp[match(base$SEQN, sp$SEQN)]
    for (cn in names(CAUSES)) for (t in TIMES) {
      s <- Score(list(deephit = sp[[pcol("deephit", cn, t)]]), formula = f_main, data = data.frame(base),
                 times = t, cause = CAUSES[[cn]], metrics = c("auc", "brier"), summary = "ipa",
                 null.model = TRUE, se.fit = FALSE, conservative = TRUE,
                 cens.model = if (CENS == "km") "km" else "cox",
                 progress.bar = NULL)
      b <- as.data.frame(s$Brier$score); a <- as.data.frame(s$AUC$score)
      ss[[length(ss) + 1]] <- data.frame(seed = basename(f), cause = cn, time = t,
        IPA = b$IPA[b$model == "deephit"], AUC = a$AUC[a$model == "deephit"])
    }
  }
  ss <- do.call(rbind, ss)
  seed_sd <- aggregate(cbind(IPA, AUC) ~ cause + time, ss, sd)
  names(seed_sd)[3:4] <- c("IPA_seed_sd", "AUC_seed_sd")
  seed_sd$n_seeds <- length(seed_files)
  write_csv(seed_sd, file.path(out_dir, "seed_sd.csv"))
  con <- merge(con, seed_sd, by = c("cause", "time"), all.x = TRUE)
  con$seed_sd <- ifelse(con$model == "deephit",
                        ifelse(con$metric == "IPA", con$IPA_seed_sd, con$AUC_seed_sd), NA)
  con$IPA_seed_sd <- con$AUC_seed_sd <- con$n_seeds <- NULL
  con$ci_narrower_than_seed_sd <- ifelse(is.na(con$seed_sd), NA, (con$upper - con$lower) < con$seed_sd)
}
con <- con[order(con$h, con$cause, -con$time), ]
write_csv(con, file.path(out_dir, "contrasts.csv"))

# hypothesis verdicts (registered rules)
verdict <- function(h, rows) {
  if (h %in% c("H1", "H2", "H3", "H4"))
    return(ifelse(all(rows$class == "meaningful (favours model)"), "supported", "not supported"))
  ok <- rows$class %in% c("no relevant difference", "detectable but negligible")
  ifelse(all(ok), "supported", "not supported")
}
hyp <- do.call(rbind, lapply(split(con, list(con$h, con$cause, con$time), drop = TRUE), function(r)
  data.frame(h = r$h[1], cause = r$cause[1], time = r$time[1],
             horizon = ifelse(r$time[1] == 120, "10 y (primary)", "5 y (secondary)"),
             contrasts = paste(sprintf("%s-%s %s %+.4f [%+.4f, %+.4f] %s", r$model, r$ref, r$metric,
                                       r$est, r$lower, r$upper, r$class), collapse = " | "),
             verdict = verdict(r$h[1], r))))
hyp <- hyp[order(hyp$h, hyp$cause, -hyp$time), ]
write_csv(hyp, file.path(out_dir, "hypotheses.csv"))

# calibration pooled (mean over imputations)
cal_sum <- aggregate(cbind(ICI, E50, E90, mean_pred, observed_AJ, OE) ~ model + cause + time,
                     calib, mean, na.action = na.pass)
# o/e from the pooled means (observed risk over mean predicted risk). averaging the
# per-imputation ratios instead drifts towards 1 for a model that varies between
# imputations (deephit), so it is recomputed here
cal_sum$OE <- cal_sum$observed_AJ / cal_sum$mean_pred
write_csv(cal_sum, file.path(out_dir, "calibration_summary.csv"))
write_csv(aggregate(cbind(predicted, observed) ~ model + cause + time + pct, curves, mean),
          file.path(out_dir, "calibration_curves.csv"))

# sensitivity: km censoring
sens_p <- pool_by(sens, c("h", "model", "ref", "metric", "cause", "time"))
sens_p$class <- classify(sens_p$lower, sens_p$upper, THR[sens_p$metric])
write_csv(sens_p, file.path(out_dir, if (CENS == "km") "sensitivity_cycle.csv" else "sensitivity_km.csv"))


# --- subgroups ----------------------------------------------------------------
if (do_subgroups) {
  say("\nsubgroups...")
  sg_vars <- c("sex", "age_group", "race_ethnicity")
  sg <- list()
  for (m in imps) {
    p <- load_preds(m)
    for (v in sg_vars) for (lev in unique(base[[v]])) {
      rows <- which(base[[v]] == lev)
      d <- data.frame(base[rows]); pp <- p[rows]
      for (cn in names(CAUSES)) for (t in TIMES) {
        s <- tryCatch(score_one(pp, d, cn, t, f_main, contrasts = FALSE), error = function(e) NULL)
        if (is.null(s)) next
        b <- as.data.frame(s$Brier$score); a <- as.data.frame(s$AUC$score)
        aj <- prodlim(Hist(followup_months, event) ~ 1, data = d)
        obs <- as.numeric(predict(aj, times = t, cause = CAUSES[[cn]]))
        for (mod in MODELS) sg[[length(sg) + 1]] <- data.frame(
          imp = m, subgroup = v, level = as.character(lev), n = length(rows),
          events = sum(d$event == CAUSES[[cn]] & d$followup_months <= t),
          cause = cn, time = t, model = mod,
          IPA = b$IPA[b$model == mod], AUC = a$AUC[a$model == mod],
          obs = obs, mean_pred = mean(pp[[pcol(mod, cn, t)]]))
      }
    }
  }
  sg <- do.call(rbind, sg)
  sg_p <- aggregate(cbind(IPA, AUC, obs, mean_pred) ~ subgroup + level + n + events + cause + time + model, sg, mean)
  sg_p$OE <- sg_p$obs / sg_p$mean_pred
  sg_p$obs <- NULL; sg_p$mean_pred <- NULL
  write_csv(sg_p, file.path(out_dir, "subgroups.csv"))
}


# --- print the headline ---------------------------------------------------
say("\nperformance at 10 years (pooled):")
show <- perf[perf$time == 120 & perf$metric %in% c("IPA", "AUC"), c("cause", "model", "metric", "est", "lower", "upper")]
say(paste(capture.output(print(show[order(show$cause, show$metric, show$model), ], row.names = FALSE, digits = 4)), collapse = "\n"))
say("\nhypotheses:")
say(paste(capture.output(print(hyp[, c("h", "cause", "horizon", "verdict")], row.names = FALSE)), collapse = "\n"))
say("\ndone | ", format(Sys.time(), "%Y-%m-%d %H:%M"))
writeLines(report, file.path(out_dir, "v2_05_report.txt"))
