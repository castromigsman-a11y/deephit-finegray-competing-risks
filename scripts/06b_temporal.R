# step 6b - temporal validation (registered, h6)
#
# every model is fitted on the 2005-2010 cycles and scored on the 2011-2014
# cycles at 5 years, for imputations 1-10 (pooled with rubin's rules):
#   null (aalen-johansen), age + sex, fine-gray, fine-gray + splines,
#   cause-specific cox (fitted here) and deephit (from 06a).
# scoring is the same as the main analysis: riskRegression::Score with marginal
# kaplan-meier censoring weights, ipa, brier, time-dependent auc, paired
# contrasts; calibration-in-the-large and austin ici.
#
# h6 (registered): no contrast that is meaningful in cross-validation (at 5 y)
# becomes meaningful in the opposite direction in the temporal validation.
# the test set has 92 cancer deaths within 5 years (fewer than 100), so the
# cancer results are reported as imprecise, as registered.
#
# usage (from the project folder, after 06a):
#   Rscript scripts/06b_temporal.R
#   Rscript scripts/06b_temporal.R --dh-dir data/v2_06_temporal/deephit_refit --out results_refit
#       post-hoc: deephit with fits that stopped learning refitted (only if 06a made that folder)
#
# writes into data/v2_06_temporal/<results>/:
#   performance.csv, contrasts.csv, calibration.csv, h6.csv, v2_06b_report.txt

suppressPackageStartupMessages({
  library(survival); library(splines); library(prodlim); library(riskRegression)
  library(data.table); library(readr)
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
root <- find_root()
args <- commandArgs(trailingOnly = TRUE)
argval <- function(flag, default) if (flag %in% args) args[which(args == flag) + 1] else default
imps   <- eval(parse(text = argval("--imps", "1:10")))
tdir   <- file.path(root, "data", "v2_06_temporal")
dh_dir <- argval("--dh-dir", file.path(tdir, "deephit"))
if (!grepl("^(/|[A-Za-z]:)", dh_dir)) dh_dir <- file.path(root, dh_dir)
out_dir <- file.path(tdir, argval("--out", "results"))
cv_dir  <- file.path(root, "data", argval("--cv", "v2_05_evaluation_km"))
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

# model helpers from step 3, so the regression models are fitted identically
src <- readLines(file.path(root, "scripts", "03_regression.R"))
eval(parse(text = src[grep("^# --- model helpers", src):(grep("^# --- 1. pipeline", src) - 1)]))

report <- character()
say <- function(...) { m <- paste0(...); cat(m, "\n"); report <<- c(report, m) }
say("06b_temporal | ", format(Sys.time(), "%Y-%m-%d %H:%M"), " | deephit from ", dh_dir)

T5 <- 60
CAUSES <- c(cv = 1, cancer = 2)
MODELS <- c("agesex", "fg", "fg_spline", "csc", "deephit")
THR <- c(AUC = 0.01, IPA = 0.01)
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

cont <- c("age", "poverty_ratio", "bmi", "systolic_bp", "diastolic_bp", "hba1c",
          "total_cholesterol", "hdl_cholesterol", "serum_creatinine", "serum_glucose")
preds <- c(cont, "sex", "alcohol_past_year", "hypertension", "chd", "stroke",
           "race_ethnicity", "education", "smoking_status", "diabetes")
spline_vars <- c("age", "systolic_bp", "bmi", "hba1c", "serum_creatinine", "serum_glucose")

all_df <- as.data.frame(fread(file.path(root, "data", "nhanes_v2_imputed_stacked.csv")))
all_df$race_ethnicity <- factor(all_df$race_ethnicity, levels = c("NH White", "Mexican American", "Other Hispanic", "NH Black", "Other/Multi"))
all_df$education <- factor(all_df$education, levels = c("College+", "Some college", "High school/GED", "Less than HS"))
all_df$smoking_status <- factor(all_df$smoking_status, levels = c("Never", "Former", "Current"))
all_df$diabetes <- factor(all_df$diabetes, levels = c("No", "Borderline", "Yes"))
all_df <- set_evf(all_df)
train_cyc <- c("2005-2006", "2007-2008", "2009-2010")
test_cyc  <- c("2011-2012", "2013-2014")

# austin et al. calibration at 5 y on the test set
calibrate <- function(pred, time, event, cause, t) {
  p <- pmin(pmax(pred, 1e-6), 1 - 1e-6)
  d <- data.frame(time = time, evf = factor(event, 0:3, c("censor", "cv", "cancer", "other")),
                  cll = log(-log(1 - p)))
  k <- quantile(d$cll, c(0.1, 0.5, 0.9), names = FALSE)
  if (length(unique(k)) < 3) return(NA)
  fgd <- finegray(Surv(time, evf) ~ cll, data = d, etype = levels(d$evf)[cause + 1])
  fit <- tryCatch(coxph(Surv(fgstart, fgstop, fgstatus) ~ ns(cll, knots = k[2], Boundary.knots = k[c(1, 3)]),
                        data = fgd, weights = fgwt, model = TRUE), error = function(e) NULL)
  if (is.null(fit)) return(NA)
  obs <- 1 - exp(-H0_at(fit, t) * exp(lp_new(fit, d)))
  mean(abs(p - obs))
}

per <- list(); con <- list(); cal <- list()
for (m in imps) {
  t0 <- Sys.time()
  d <- all_df[all_df$.imp == m, ]
  tr <- d[d$cycle %in% train_cyc, ]; te <- d[d$cycle %in% test_cyc, ]
  if (m == imps[1]) say("train: ", nrow(tr), " adults | test: ", nrow(te), " adults | 5-y deaths in test: cv ",
                        sum(te$event == 1 & te$followup_months <= T5), ", cancer ",
                        sum(te$event == 2 & te$followup_months <= T5))
  rhs_lin <- paste(preds, collapse = " + ")
  rhs_spl <- paste(c(sapply(spline_vars, spline_term, train = tr), setdiff(preds, spline_vars)), collapse = " + ")
  rhs_as  <- paste(spline_term("age", tr), "+ sex")
  p <- data.frame(SEQN = te$SEQN)
  for (cn in names(CAUSES)) {
    for (mod in c("agesex", "fg", "fg_spline")) {
      rhs <- switch(mod, agesex = rhs_as, fg = rhs_lin, fg_spline = rhs_spl)
      fit <- fit_fg(tr, rhs, CAUSES[[cn]], preds)
      if (is.null(fit)) say("!! imputation ", m, " ", mod, " ", cn, " did not converge")
      p[[paste0(mod, "_", cn)]] <- predict_fg(fit, te, T5)[, 1]
    }
  }
  csc <- CSC(as.formula(paste("Hist(followup_months, event) ~", rhs_lin)),
             data = tr[, c("followup_months", "event", preds)], cause = 1)
  for (cn in names(CAUSES)) p[[paste0("csc_", cn)]] <-
    predictRisk(csc, newdata = te, times = T5, cause = CAUSES[[cn]], product.limit = FALSE)[, 1]
  dhp <- fread(file.path(dh_dir, sprintf("pred_imp%02d.csv", m)))
  dhp <- dhp[match(te$SEQN, dhp$SEQN)]
  stopifnot(identical(dhp$SEQN, te$SEQN))
  p$deephit_cv <- dhp$deephit_cv_60; p$deephit_cancer <- dhp$deephit_cancer_60

  ted <- data.frame(followup_months = te$followup_months, event = te$event)
  for (cn in names(CAUSES)) {
    pl <- setNames(lapply(MODELS, function(mm) p[[paste0(mm, "_", cn)]]), MODELS)
    s <- Score(pl, formula = Hist(followup_months, event) ~ 1, data = ted, times = T5,
               cause = CAUSES[[cn]], metrics = c("auc", "brier"), summary = "ipa",
               null.model = TRUE, contrasts = TRUE, se.fit = TRUE, conf.int = TRUE,
               cens.model = "km", conservative = TRUE, progress.bar = NULL)
    b <- as.data.frame(s$Brier$score); a <- as.data.frame(s$AUC$score)
    bnull <- b$Brier[b$model == "Null model"]
    bvn <- as.data.frame(s$Brier$contrasts); bvn <- bvn[bvn$reference == "Null model", ]
    aj <- as.numeric(predict(prodlim(Hist(followup_months, event) ~ 1, data = ted), times = T5, cause = CAUSES[[cn]]))
    for (mod in MODELS) {
      per[[length(per) + 1]] <- data.frame(imp = m, cause = cn, model = mod,
        metric = c("Brier", "IPA", "AUC"),
        est = c(b$Brier[b$model == mod], b$IPA[b$model == mod], a$AUC[a$model == mod]),
        se = c(b$se[b$model == mod], bvn$se[bvn$model == mod] / bnull, a$se[a$model == mod]))
      pr <- p[[paste0(mod, "_", cn)]]
      cal[[length(cal) + 1]] <- data.frame(imp = m, cause = cn, model = mod, mean_pred = mean(pr),
        observed_AJ = aj, OE = aj / mean(pr),
        ICI = calibrate(pr, ted$followup_months, ted$event, CAUSES[[cn]], T5))
    }
    bc <- as.data.frame(s$Brier$contrasts); ac <- as.data.frame(s$AUC$contrasts)
    get_delta <- function(tab, col, mod, ref) {
      r <- tab[tab$model == mod & tab$reference == ref, ]
      if (nrow(r)) return(c(r[[col]], r$se))
      r <- tab[tab$model == ref & tab$reference == mod, ]
      c(-r[[col]], r$se)
    }
    for (i in seq_len(nrow(CONTRASTS))) {
      cc <- CONTRASTS[i, ]
      if (cc$metric == "AUC") { x <- get_delta(ac, "delta.AUC", cc$model, cc$ref); est <- x[1]; se <- x[2] }
      else { x <- get_delta(bc, "delta.Brier", cc$model, cc$ref); est <- -x[1] / bnull; se <- x[2] / bnull }
      con[[length(con) + 1]] <- data.frame(imp = m, cause = cn, h = cc$h, model = cc$model,
                                           ref = cc$ref, metric = cc$metric, est = est, se = se)
    }
  }
  say(sprintf("imputation %d: %.1f min", m, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
}
per <- do.call(rbind, per); con <- do.call(rbind, con); cal <- do.call(rbind, cal)

rubin <- function(est, se) {
  M <- length(est); qbar <- mean(est)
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

perf <- pool_by(per, c("model", "cause", "metric"))
write_csv(perf, file.path(out_dir, "performance.csv"))
cp <- pool_by(con, c("h", "model", "ref", "metric", "cause"))
cp$class <- classify(cp$lower, cp$upper, THR[cp$metric])
write_csv(cp, file.path(out_dir, "contrasts.csv"))
calp <- aggregate(cbind(mean_pred, observed_AJ, OE, ICI) ~ model + cause, cal, mean, na.action = na.pass)
calp$OE <- calp$observed_AJ / calp$mean_pred      # from the pooled means, as in step 5
write_csv(calp, file.path(out_dir, "calibration.csv"))

# h6: compare with the cross-validation classes at 5 years
cvc <- read_csv(file.path(cv_dir, "contrasts.csv"), show_col_types = FALSE)
cvc <- cvc[cvc$time == T5, c("h", "model", "ref", "metric", "cause", "est", "class")]
names(cvc)[6:7] <- c("cv_est", "cv_class")
h6 <- merge(cvc, cp[, c("h", "model", "ref", "metric", "cause", "est", "lower", "upper", "class")],
            by = c("h", "model", "ref", "metric", "cause"))
names(h6)[8:11] <- c("temporal_est", "temporal_lower", "temporal_upper", "temporal_class")
h6$reversal <- (h6$cv_class == "meaningful (favours model)" & h6$temporal_class == "meaningful (favours reference)") |
               (h6$cv_class == "meaningful (favours reference)" & h6$temporal_class == "meaningful (favours model)")
write_csv(h6, file.path(out_dir, "h6.csv"))
n_meaningful_cv <- sum(grepl("^meaningful", h6$cv_class))
say("\nh6: ", n_meaningful_cv, " contrasts meaningful in cross-validation at 5 y; ",
    sum(h6$reversal), " reversed in the temporal validation -> ",
    ifelse(any(h6$reversal), "NOT supported", "supported"),
    if (n_meaningful_cv == 0) " (trivially: no cross-validation contrast was meaningful)" else "")

say("\ntemporal performance at 5 y (pooled):")
sh <- perf[perf$metric %in% c("AUC", "IPA"), c("cause", "model", "metric", "est", "lower", "upper")]
say(paste(capture.output(print(sh[order(sh$cause, sh$metric, sh$model), ], row.names = FALSE, digits = 4)), collapse = "\n"))
say("\ncalibration (observed / expected):")
say(paste(capture.output(print(calp, row.names = FALSE, digits = 3)), collapse = "\n"))
say("\ndone | ", format(Sys.time(), "%Y-%m-%d %H:%M"))
writeLines(report, file.path(out_dir, "v2_06b_report.txt"))
