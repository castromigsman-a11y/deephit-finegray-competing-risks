# step 3 - regression models, 5-fold cv over imputations 1-10
#
# what it does, in order:
#   1. pipeline check (registered positive control): runs the v2 fine-gray code
#      on the THESIS data (v1 imputation 1, v1 folds) and checks the 10-year
#      c-index, thesis formula, is within 0.01 of the thesis values
#      (cv 0.899, cancer 0.855). if not, it stops before touching v2 data.
#   2. makes the v2 folds (stratified by event type, seed 2024, same loop as
#      part 4) and saves them, so deephit uses exactly the same splits.
#   3. for each imputation and fold, fits on the training part and predicts the
#      test part at 60 and 120 months:
#        null       aalen-johansen, no predictors
#        agesex     fine-gray, spline(age) + sex
#        fg         fine-gray, all 19 predictors, linear
#        fg_spline  fine-gray, splines for age, sbp, bmi, hba1c, creatinine, glucose
#        csc        cause-specific cox for all 3 causes, combined into cifs
#   4. on the full data of each imputation: fine-gray and cause-specific cox
#      coefficients, pooled with rubin's rules (for the article tables).
#   5. on imputation 1: proportional (subdistribution) hazards checks. these are
#      reported only, no model changes because of them (as registered).
#
# fine-gray is fitted as survival::finegray() + weighted coxph. that is the same
# estimator as cmprsk::crr, just much faster, and it takes spline terms.
#
# usage (from the project folder):
#   Rscript scripts/03_regression.R                  all of it, imputations 1-10
#   Rscript scripts/03_regression.R --check-only     only step 1
#   Rscript scripts/03_regression.R --imps 1         only imputation 1 (quick test)
# rstudio: source("<path>/scripts/03_regression.R") runs all of it.
# finished imputations are skipped on a rerun, so it can be stopped and resumed.
#
# needs: survival, riskRegression, prodlim, readr
#   install.packages(c("riskRegression", "prodlim"))
#
# reads   <thesis-dir>/nhanes_imputed_stacked.csv, <thesis-dir>/cv_fold_indices.csv  (thesis data, for the check;
#           --thesis-dir <folder>. without them the recorded check in data/ is used)
#         <project>/data/nhanes_v2_imputed_stacked.csv
# writes  <project>/data/v2_03_pipeline_check.csv
#         <project>/data/v2_cv_folds.csv
#         <project>/data/v2_03_oof/oof_imp01.csv ... oof_imp10.csv
#         <project>/data/v2_03_coefficients.csv
#         <project>/data/v2_03_ph_checks.csv
#         <project>/data/v2_03_report.txt

suppressPackageStartupMessages({
  library(survival)
  library(splines)
  library(prodlim)
  library(riskRegression)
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
check_only <- "--check-only" %in% args
imps <- 1:10
if ("--imps" %in% args) imps <- eval(parse(text = args[which(args == "--imps") + 1]))
if ("--root" %in% args) root <- args[which(args == "--root") + 1]
v2_dir  <- file.path(root, "data")
oof_dir <- file.path(v2_dir, "v2_03_oof")
dir.create(oof_dir, showWarnings = FALSE, recursive = TRUE)

TIMES  <- c(60, 120)
CAUSES <- c(cv = 1, cancer = 2)
SEED   <- 2024

report <- character()
say <- function(...) {
  msg <- paste0(...)
  cat(msg, "\n")
  report <<- c(report, msg)
}
save_report <- function() writeLines(report, file.path(v2_dir, "v2_03_report.txt"))

say("v2_03_regression | ", format(Sys.time(), "%Y-%m-%d %H:%M"),
    " | imputations ", paste(range(imps), collapse = "-"))


# --- model helpers ----------------------------------------------------------
# coxph with the registered convergence rule: default iterations, then double,
# then give up (NULL) and the caller records the failure
fit_coxph <- function(formula, data, weights = NULL) {
  # coxph looks weights up as a column of data, so give it a fixed column name
  # (passing data[[x]] would be looked up in the formula's environment instead)
  data$.w <- if (is.null(weights)) 1 else data[[weights]]
  for (it in c(20, 40)) {
    fit <- tryCatch(
      coxph(formula, data = data, weights = .w, iter.max = it, model = TRUE),
      error = function(e) NULL)
    if (!is.null(fit) && fit$iter < it && all(is.finite(coef(fit)))) return(fit)
  }
  NULL
}

# cumulative baseline hazard at the horizons, at covariates = 0
H0_at <- function(fit, times) {
  bh <- basehaz(fit, centered = FALSE)
  sapply(times, function(t) {
    i <- which(bh$time <= t)
    if (length(i)) bh$hazard[max(i)] else 0
  })
}

# linear predictor for new data, covariates = 0 reference (matches H0_at).
# goes through the model terms so spline knots from training are reused
lp_new <- function(fit, newdata) {
  tt <- delete.response(terms(fit))
  mf <- model.frame(tt, newdata, na.action = na.pass, xlev = fit$xlevels)
  mm <- model.matrix(tt, mf, xlev = fit$xlevels)
  b <- coef(fit)
  drop(mm[, names(b), drop = FALSE] %*% b)
}

# fine-gray for one cause: expand with finegray(), fit weighted coxph.
# rhs is the right-hand side of the formula as text
fit_fg <- function(train, rhs, cause, vars) {
  d <- train[, c("followup_months", "evf", vars)]
  fgd <- finegray(Surv(followup_months, evf) ~ ., data = d,
                  etype = levels(train$evf)[cause + 1])
  fit_coxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~", rhs)), fgd, weights = "fgwt")
}

predict_fg <- function(fit, newdata, times) {
  if (is.null(fit)) return(matrix(NA_real_, nrow(newdata), length(times)))
  1 - exp(-outer(exp(lp_new(fit, newdata)), H0_at(fit, times)))
}

# spline terms written out with knots from the TRAINING data (10/50/90th pct).
# ns() with these knots = restricted cubic spline with 3 knots
spline_term <- function(x, train) {
  k <- quantile(train[[x]], c(0.1, 0.5, 0.9), names = FALSE)
  sprintf("ns(%s, knots = %.6g, Boundary.knots = c(%.6g, %.6g))", x, k[2], k[1], k[3])
}

# thesis time-dependent c-index (part 4 compute_ctd), used only for the check
compute_ctd <- function(pred_risk, ftime, fstatus, cause, horizon) {
  event_idx <- which(fstatus == cause & ftime <= horizon)
  conc <- disc <- tied <- 0
  for (i in event_idx) {
    comp <- which(ftime > ftime[i])
    d <- pred_risk[i] - pred_risk[comp]
    conc <- conc + sum(d > 0); disc <- disc + sum(d < 0); tied <- tied + 0.5 * sum(d == 0)
  }
  (conc + tied) / (conc + disc + tied)
}

set_evf <- function(df) {
  df$evf <- factor(df$event, levels = 0:3, labels = c("censor", "cv", "cancer", "other"))
  df
}


# --- 1. pipeline check on the thesis data -----------------------------------
say("\n--- 1. pipeline check (thesis data) ---")
thesis_dir <- if ("--thesis-dir" %in% args) args[which(args == "--thesis-dir") + 1] else root
v1_path   <- file.path(thesis_dir, "nhanes_imputed_stacked.csv")
v1_folds  <- file.path(thesis_dir, "cv_fold_indices.csv")
# recorded result: this machine's own earlier run (data/), else the copy kept in
# the repository (checks/), which is the run made before any v2 model was fitted
recorded  <- c(file.path(v2_dir, "v2_03_pipeline_check.csv"),
               file.path(root, "checks", "v2_03_pipeline_check.csv"))
recorded  <- recorded[file.exists(recorded)][1]
skip_check <- FALSE
if (!file.exists(v1_path) || !file.exists(v1_folds)) {
  if (!is.na(recorded) && all(read_csv(recorded, show_col_types = FALSE)$pass)) {
    say("  thesis files not found in ", thesis_dir, "; using the recorded check in ",
        sub(paste0("^", root, "/?"), "", recorded), " (all PASS):")
    rc <- read_csv(recorded, show_col_types = FALSE)
    for (i in seq_len(nrow(rc))) say(sprintf("  %-6s  v2 code %.4f  thesis %.3f  diff %+.4f  PASS",
                                             rc$cause[i], rc$ctd[i], rc$thesis[i], rc$diff[i]))
    skip_check <- TRUE
  } else {
    stop("the pipeline check needs the thesis files nhanes_imputed_stacked.csv and ",
         "cv_fold_indices.csv (pass --thesis-dir <folder with them>), or the recorded ",
         "result in checks/v2_03_pipeline_check.csv")
  }
}
if (!skip_check) {
  v1 <- suppressMessages(read_csv(v1_path, show_col_types = FALSE))
  v1 <- as.data.frame(v1[v1$.imp == 1, ])
  # same followup patch as part 4 (the merge in part 2.5 duplicated the column)
  if ("followup_months...6" %in% names(v1)) v1$followup_months <- v1$followup_months...6
  if (all(is.na(v1$followup_months))) v1$followup_months <- v1$followup_years * 12
  v1 <- merge(v1, read_csv(v1_folds, show_col_types = FALSE), by = "SEQN", sort = FALSE)
  v1 <- set_evf(v1)

  # the thesis covariate matrix from part 4, column for column
  v1x <- with(v1, data.frame(
    age, sex, poverty_ratio, bmi, systolic_bp, diastolic_bp, hypertension, diabetes,
    chd, stroke, alcohol_past_yr = alcohol_past_year, hba1c,
    total_chol = total_cholesterol, hdl_chol = hdl_cholesterol,
    creatinine = serum_creatinine, fasting_glucose,
    race_mexican  = as.numeric(race_ethnicity == "Mexican American"),
    race_oth_hisp = as.numeric(race_ethnicity == "Other Hispanic"),
    race_nh_black = as.numeric(race_ethnicity == "NH Black"),
    race_other    = as.numeric(race_ethnicity == "Other/Multi"),
    edu_less_hs   = as.numeric(education == "Less than HS"),
    edu_hs_ged    = as.numeric(education == "High school/GED"),
    edu_some_col  = as.numeric(education == "Some college"),
    smoke_former  = as.numeric(smoking_status == "Former"),
    smoke_current = as.numeric(smoking_status == "Current")))
  v1 <- cbind(v1[, c("SEQN", "fold", "followup_months", "event", "evf")], v1x)
  v1_vars <- names(v1x)
  v1_rhs  <- paste(v1_vars, collapse = " + ")

  THESIS <- c(cv = 0.899, cancer = 0.855)
  chk <- data.frame()
  for (k in 1:5) {
    tr <- v1[v1$fold != k, ]; te <- v1[v1$fold == k, ]
    for (cn in names(CAUSES)) {
      fit <- fit_fg(tr, v1_rhs, CAUSES[[cn]], v1_vars)
      cif <- predict_fg(fit, te, 120)[, 1]
      chk <- rbind(chk, data.frame(fold = k, cause = cn,
        ctd = compute_ctd(cif, te$followup_months, te$event, CAUSES[[cn]], 120)))
    }
  }
  chk_sum <- aggregate(ctd ~ cause, chk, mean)
  chk_sum$thesis <- THESIS[chk_sum$cause]
  chk_sum$diff <- chk_sum$ctd - chk_sum$thesis
  chk_sum$pass <- abs(chk_sum$diff) <= 0.01
  write_csv(chk_sum, file.path(v2_dir, "v2_03_pipeline_check.csv"))
  for (i in seq_len(nrow(chk_sum))) {
    say(sprintf("  %-6s  v2 code %.4f  thesis %.3f  diff %+.4f  %s", chk_sum$cause[i],
                chk_sum$ctd[i], chk_sum$thesis[i], chk_sum$diff[i],
                ifelse(chk_sum$pass[i], "PASS", "FAIL")))
  }
  rm(v1, v1x)
  if (!all(chk_sum$pass)) {
    save_report()
    stop("pipeline check failed: stopping before any v2 model, as registered")
  }
}
if (check_only) { save_report(); quit(save = "no") }


# --- 2. v2 data and folds ---------------------------------------------------
say("\n--- 2. v2 data and folds ---")
all_df <- as.data.frame(read_csv(file.path(v2_dir, "nhanes_v2_imputed_stacked.csv"),
                                 show_col_types = FALSE))
all_df$race_ethnicity <- factor(all_df$race_ethnicity,
  levels = c("NH White", "Mexican American", "Other Hispanic", "NH Black", "Other/Multi"))
all_df$education <- factor(all_df$education,
  levels = c("College+", "Some college", "High school/GED", "Less than HS"))
all_df$smoking_status <- factor(all_df$smoking_status, levels = c("Never", "Former", "Current"))
all_df$diabetes <- factor(all_df$diabetes, levels = c("No", "Borderline", "Yes"))
all_df <- set_evf(all_df)

d1 <- all_df[all_df$.imp == 1, ]
say("imputation 1: ", nrow(d1), " adults; events ",
    paste(names(table(d1$event)), table(d1$event), sep = "=", collapse = " "))

# folds: same loop as part 4, on the v2 cohort in file order
folds_path <- file.path(v2_dir, "v2_cv_folds.csv")
set.seed(SEED)
fold_ids <- rep(NA_integer_, nrow(d1))
for (evt in unique(d1$event)) {
  idx <- which(d1$event == evt)
  fold_ids[sample(idx)] <- rep(1:5, length.out = length(idx))
}
folds <- data.frame(SEQN = d1$SEQN, fold = fold_ids)
if (file.exists(folds_path)) {
  old <- read_csv(folds_path, show_col_types = FALSE)
  if (!identical(as.integer(old$fold), folds$fold) || !identical(old$SEQN, folds$SEQN))
    stop("v2_cv_folds.csv exists but differs from the folds made now; delete it only if the cohort changed on purpose")
} else {
  write_csv(folds, folds_path)
}
say("fold sizes: ", paste(table(folds$fold), collapse = ", "))
print(table(fold = folds$fold, event = d1$event))

cont <- c("age", "poverty_ratio", "bmi", "systolic_bp", "diastolic_bp", "hba1c",
          "total_cholesterol", "hdl_cholesterol", "serum_creatinine", "serum_glucose")
bin  <- c("sex", "alcohol_past_year", "hypertension", "chd", "stroke")
cat_ <- c("race_ethnicity", "education", "smoking_status", "diabetes")
preds <- c(cont, bin, cat_)
spline_vars <- c("age", "systolic_bp", "bmi", "hba1c", "serum_creatinine", "serum_glucose")


# --- 3. out-of-fold predictions ---------------------------------------------
say("\n--- 3. out-of-fold predictions ---")
failures <- data.frame()
for (m in imps) {
  out_path <- file.path(oof_dir, sprintf("oof_imp%02d.csv", m))
  if (file.exists(out_path)) { say("imputation ", m, ": already done, skipped"); next }
  t0 <- Sys.time()
  d <- all_df[all_df$.imp == m, ]
  stopifnot(identical(d$SEQN, folds$SEQN))
  d$fold <- folds$fold
  res <- list()

  for (k in 1:5) {
    tr <- d[d$fold != k, ]; te <- d[d$fold == k, ]
    rhs_lin <- paste(preds, collapse = " + ")
    rhs_spl <- paste(c(sapply(spline_vars, spline_term, train = tr),
                       setdiff(preds, spline_vars)), collapse = " + ")
    rhs_as  <- paste(spline_term("age", tr), "+ sex")
    out <- data.frame(SEQN = te$SEQN, imp = m, fold = k)

    # null: aalen-johansen on the training part
    aj <- prodlim(Hist(followup_months, event) ~ 1, data = tr)
    for (cn in names(CAUSES)) {
      # same value for everyone (no predictors), so prodlim gives one number per time
      p <- as.numeric(predict(aj, times = TIMES, cause = CAUSES[[cn]]))
      out[[paste0("null_", cn, "_60")]]  <- p[1]
      out[[paste0("null_", cn, "_120")]] <- p[2]
    }

    # the three fine-gray models
    for (mod in c("agesex", "fg", "fg_spline")) {
      rhs <- switch(mod, agesex = rhs_as, fg = rhs_lin, fg_spline = rhs_spl)
      for (cn in names(CAUSES)) {
        fit <- fit_fg(tr, rhs, CAUSES[[cn]], preds)
        if (is.null(fit)) failures <- rbind(failures, data.frame(imp = m, fold = k, model = mod, cause = cn))
        p <- predict_fg(fit, te, TIMES)
        out[[paste0(mod, "_", cn, "_60")]]  <- p[, 1]
        out[[paste0(mod, "_", cn, "_120")]] <- p[, 2]
      }
    }

    # cause-specific cox, all three causes, combined into cifs
    csc <- tryCatch(CSC(as.formula(paste("Hist(followup_months, event) ~", rhs_lin)),
                        data = tr[, c("followup_months", "event", preds)], cause = 1),
                    error = function(e) NULL)
    if (is.null(csc)) {
      failures <- rbind(failures, data.frame(imp = m, fold = k, model = "csc", cause = "all"))
    }
    for (cn in names(CAUSES)) {
      p <- if (is.null(csc)) matrix(NA_real_, nrow(te), 2)
           else predictRisk(csc, newdata = te, times = TIMES, cause = CAUSES[[cn]],
                            product.limit = FALSE)   # exp(-cumhaz) form, always within [0, 1]
      out[[paste0("csc_", cn, "_60")]]  <- p[, 1]
      out[[paste0("csc_", cn, "_120")]] <- p[, 2]
    }
    res[[k]] <- out
  }

  res <- do.call(rbind, res)
  res <- res[match(d$SEQN, res$SEQN), ]
  pc <- res[, -(1:3)]
  n_out <- sum(pc < 0 | pc > 1, na.rm = TRUE)
  if (n_out) say("!! imputation ", m, ": ", n_out, " predictions outside [0, 1]")
  write_csv(res, out_path)
  say(sprintf("imputation %d: done in %.1f min", m, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  save_report()
}
if (nrow(failures)) {
  say("!! models that did not converge (predictions left empty):")
  say(paste(capture.output(print(failures)), collapse = "\n"))
} else {
  say("all models converged")
}


# --- 4. full-data coefficients, pooled over imputations ---------------------
say("\n--- 4. coefficients (full data, pooled over imputations) ---")
# steps for reporting: hazard ratio per this many units
STEP <- c(age = 10, systolic_bp = 10, diastolic_bp = 10, bmi = 5, hba1c = 1,
          total_cholesterol = 10, hdl_cholesterol = 10, serum_glucose = 10,
          serum_creatinine = 0.5, poverty_ratio = 1)
rhs_lin <- paste(preds, collapse = " + ")
coefs <- list()
for (m in imps) {
  d <- all_df[all_df$.imp == m, ]
  for (cn in names(CAUSES)) {
    f <- fit_fg(d, rhs_lin, CAUSES[[cn]], preds)
    if (!is.null(f)) coefs[[length(coefs) + 1]] <-
      data.frame(imp = m, model = "fine_gray", cause = cn, term = names(coef(f)),
                 coef = coef(f), var = diag(vcov(f)))
  }
  for (ev in 1:3) {
    d$ev_k <- as.integer(d$event == ev)
    f <- fit_coxph(as.formula(paste("Surv(followup_months, ev_k) ~", rhs_lin)), d)
    if (!is.null(f)) coefs[[length(coefs) + 1]] <-
      data.frame(imp = m, model = "cause_specific_cox", cause = c("cv", "cancer", "other")[ev],
                 term = names(coef(f)), coef = coef(f), var = diag(vcov(f)))
  }
}
coefs <- do.call(rbind, coefs)
pool <- do.call(rbind, lapply(split(coefs, list(coefs$model, coefs$cause, coefs$term), drop = TRUE), function(g) {
  M <- nrow(g); qbar <- mean(g$coef); ubar <- mean(g$var)
  b <- if (M > 1) var(g$coef) else 0
  se <- sqrt(ubar + (1 + 1 / M) * b)
  step <- if (g$term[1] %in% names(STEP)) STEP[[g$term[1]]] else 1
  data.frame(model = g$model[1], cause = g$cause[1], term = g$term[1], m = M,
             coef = qbar, se = se, step = step,
             HR_step = exp(qbar * step), lower = exp((qbar - 1.96 * se) * step),
             upper = exp((qbar + 1.96 * se) * step), p = 2 * pnorm(-abs(qbar / se)))
}))
write_csv(pool, file.path(v2_dir, "v2_03_coefficients.csv"))
say("wrote v2_03_coefficients.csv (", nrow(pool), " rows)")


# --- 5. proportional hazards checks (imputation 1, reported only) -----------
say("\n--- 5. proportional hazards checks (imputation 1) ---")
d <- all_df[all_df$.imp == min(imps), ]
ph <- list()
for (cn in names(CAUSES)) {
  f <- fit_fg(d, rhs_lin, CAUSES[[cn]], preds)
  z <- cox.zph(f, transform = "log")$table
  ph[[length(ph) + 1]] <- data.frame(model = "fine_gray", cause = cn, term = rownames(z), z)
}
for (ev in 1:3) {
  d$ev_k <- as.integer(d$event == ev)
  f <- fit_coxph(as.formula(paste("Surv(followup_months, ev_k) ~", rhs_lin)), d)
  z <- cox.zph(f, transform = "km")$table
  ph[[length(ph) + 1]] <- data.frame(model = "cause_specific_cox",
                                     cause = c("cv", "cancer", "other")[ev], term = rownames(z), z)
}
ph <- do.call(rbind, ph); rownames(ph) <- NULL
write_csv(ph, file.path(v2_dir, "v2_03_ph_checks.csv"))
glob <- ph[ph$term == "GLOBAL", c("model", "cause", "p")]
say(paste(capture.output(print(glob, row.names = FALSE)), collapse = "\n"))

say("\ndone | ", format(Sys.time(), "%Y-%m-%d %H:%M"))
save_report()
