# step 11 - post-hoc sensitivity analysis (not registered): imputation inside each fold
#
# reviewer question: the main analysis imputed the full cohort once (step 2), with
# event type and follow-up time as auxiliary predictors, before the folds were
# made. the test folds' imputed values therefore drew on their own outcomes. this
# script repeats the regression models with the imputation done inside each fold:
#   - training part: mice on the training rows only, with the same methods and
#     auxiliary predictors as step 2 (outcome included, as for model development)
#   - test part: imputed from a model fitted on the training rows only, WITHOUT
#     event type and follow-up time as predictors (mice's ignore = test rows),
#     as when a model is applied to new people whose outcome is unknown
#   - then the same agesex, fine-gray, fine-gray + splines and cause-specific cox
#     models as step 3, fitted on the training part and scored on the test part
# imputation j of the training part goes with imputation j of the test part.
# deephit is not refitted here (it would need new tuning); the analysis shows how
# much the regression models' performance depends on where imputation was done.
#
# usage (from the project folder; steps 1-3 must have run, for the cohort and folds):
#   Rscript scripts/11_infold_imputation.R            5 imputations per fold
#   Rscript scripts/11_infold_imputation.R --m 2      fewer, as a quick look
# then evaluate the regression models alone:
#   Rscript scripts/05_evaluate.R --reg-dir data/v2_11_infold --no-deephit --imps 1:5 --no-subgroups --out v2_05_evaluation_infold
# finished imputations are skipped on a rerun.
#
# reads   <project>/data/nhanes_v2_preimpute.csv   (step 1)
#         <project>/data/v2_cv_folds.csv           (step 3)
# writes  <project>/data/v2_11_infold/oof_imp01.csv ...   same columns as data/v2_03_oof
#         <project>/data/v2_11_infold/v2_11_report.txt

suppressPackageStartupMessages({
  library(mice)
  library(survival)
  library(splines)
  library(prodlim)
  library(riskRegression)
  library(readr)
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
M     <- as.integer(argval("--m", "5"))
MAXIT <- 10            # as step 2
SEED  <- 2024          # as step 2; fold k uses SEED + k (training) and SEED + 100 + k (test)
TIMES <- c(60, 120)
CAUSES <- c(cv = 1, cancer = 2)

v2_dir  <- file.path(root, "data")
out_dir <- file.path(v2_dir, "v2_11_infold")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
report <- character()
say <- function(...) { msg <- paste0(...); cat(msg, "\n"); report <<- c(report, msg) }
save_report <- function() writeLines(report, file.path(out_dir, "v2_11_report.txt"))
say("v2_11_infold_imputation (POST-HOC SENSITIVITY) | ", format(Sys.time(), "%Y-%m-%d %H:%M"),
    " | m = ", M, " per fold, maxit = ", MAXIT)


# --- data, as step 2 ----------------------------------------------------------
cont <- c("age", "poverty_ratio", "bmi", "systolic_bp", "diastolic_bp", "hba1c",
          "total_cholesterol", "hdl_cholesterol", "serum_creatinine", "serum_glucose")
bin  <- c("sex", "alcohol_past_year", "hypertension", "chd", "stroke")
cat_ <- c("race_ethnicity", "education", "smoking_status", "diabetes")
preds <- c(cont, bin, cat_)
aux   <- c("event_factor", "followup_months", "cycle")
outcome_aux <- c("event_factor", "followup_months")   # left out when imputing the test part
spline_vars <- c("age", "systolic_bp", "bmi", "hba1c", "serum_creatinine", "serum_glucose")

df <- as.data.frame(read_csv(file.path(v2_dir, "nhanes_v2_preimpute.csv"), show_col_types = FALSE))
folds <- read_csv(file.path(v2_dir, "v2_cv_folds.csv"), show_col_types = FALSE)
stopifnot(identical(df$SEQN, folds$SEQN))
df$fold <- folds$fold
df$race_ethnicity <- factor(df$race_ethnicity,
  levels = c("NH White", "Mexican American", "Other Hispanic", "NH Black", "Other/Multi"))
df$education <- factor(df$education,
  levels = c("College+", "Some college", "High school/GED", "Less than HS"))
df$smoking_status <- factor(df$smoking_status, levels = c("Never", "Former", "Current"))
df$diabetes <- factor(df$diabetes, levels = c("No", "Borderline", "Yes"))
for (v in bin) df[[v]] <- factor(df[[v]], levels = c(0, 1))
df$event_factor <- factor(df$event)
df$cycle <- factor(df$cycle)
say("cohort: ", nrow(df), " adults; fold sizes ", paste(table(df$fold), collapse = ", "))

imp_vars <- c(preds, aux)
meth_for <- function(d) {
  meth <- setNames(rep("", ncol(d)), names(d))
  meth[cont] <- "pmm"; meth[bin] <- "logreg"; meth[cat_] <- "polyreg"; meth[aux] <- ""
  meth[names(d)[colSums(is.na(d)) == 0]] <- ""
  meth
}
# imputed data back to the form step 3 reads (binaries as 0/1, outcome columns)
finish <- function(imputed, rows) {
  x <- imputed[, preds]
  for (v in bin) x[[v]] <- as.integer(as.character(x[[v]]))
  cbind(df[rows, c("SEQN", "fold", "followup_months", "event")], x)
}


# --- model helpers, copied from step 3 so both fit exactly the same models ------
fit_coxph <- function(formula, data, weights = NULL) {
  data$.w <- if (is.null(weights)) 1 else data[[weights]]
  for (it in c(20, 40)) {
    fit <- tryCatch(coxph(formula, data = data, weights = .w, iter.max = it, model = TRUE),
                    error = function(e) NULL)
    if (!is.null(fit) && fit$iter < it && all(is.finite(coef(fit)))) return(fit)
  }
  NULL
}
H0_at <- function(fit, times) {
  bh <- basehaz(fit, centered = FALSE)
  sapply(times, function(t) { i <- which(bh$time <= t); if (length(i)) bh$hazard[max(i)] else 0 })
}
lp_new <- function(fit, newdata) {
  tt <- delete.response(terms(fit))
  mf <- model.frame(tt, newdata, na.action = na.pass, xlev = fit$xlevels)
  mm <- model.matrix(tt, mf, xlev = fit$xlevels)
  b <- coef(fit)
  drop(mm[, names(b), drop = FALSE] %*% b)
}
fit_fg <- function(train, rhs, cause, vars) {
  d <- train[, c("followup_months", "evf", vars)]
  fgd <- finegray(Surv(followup_months, evf) ~ ., data = d, etype = levels(train$evf)[cause + 1])
  fit_coxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~", rhs)), fgd, weights = "fgwt")
}
predict_fg <- function(fit, newdata, times) {
  if (is.null(fit)) return(matrix(NA_real_, nrow(newdata), length(times)))
  1 - exp(-outer(exp(lp_new(fit, newdata)), H0_at(fit, times)))
}
spline_term <- function(x, train) {
  k <- quantile(train[[x]], c(0.1, 0.5, 0.9), names = FALSE)
  sprintf("ns(%s, knots = %.6g, Boundary.knots = c(%.6g, %.6g))", x, k[2], k[1], k[3])
}
set_evf <- function(d) {
  d$evf <- factor(d$event, levels = 0:3, labels = c("censor", "cv", "cancer", "other"))
  d
}

fit_and_predict <- function(tr, te, j, k) {
  rhs_lin <- paste(preds, collapse = " + ")
  rhs_spl <- paste(c(sapply(spline_vars, spline_term, train = tr), setdiff(preds, spline_vars)), collapse = " + ")
  rhs_as  <- paste(spline_term("age", tr), "+ sex")
  out <- data.frame(SEQN = te$SEQN, imp = j, fold = k)
  aj <- prodlim(Hist(followup_months, event) ~ 1, data = tr)
  for (cn in names(CAUSES)) {
    p <- as.numeric(predict(aj, times = TIMES, cause = CAUSES[[cn]]))
    out[[paste0("null_", cn, "_60")]] <- p[1]; out[[paste0("null_", cn, "_120")]] <- p[2]
  }
  for (mod in c("agesex", "fg", "fg_spline")) {
    rhs <- switch(mod, agesex = rhs_as, fg = rhs_lin, fg_spline = rhs_spl)
    for (cn in names(CAUSES)) {
      fit <- fit_fg(tr, rhs, CAUSES[[cn]], preds)
      if (is.null(fit)) say("  !! ", mod, " ", cn, " did not converge (imputation ", j, ", fold ", k, ")")
      p <- predict_fg(fit, te, TIMES)
      out[[paste0(mod, "_", cn, "_60")]] <- p[, 1]; out[[paste0(mod, "_", cn, "_120")]] <- p[, 2]
    }
  }
  csc <- tryCatch(CSC(as.formula(paste("Hist(followup_months, event) ~", rhs_lin)),
                      data = tr[, c("followup_months", "event", preds)], cause = 1),
                  error = function(e) NULL)
  if (is.null(csc)) say("  !! cause-specific cox failed (imputation ", j, ", fold ", k, ")")
  for (cn in names(CAUSES)) {
    p <- if (is.null(csc)) matrix(NA_real_, nrow(te), 2)
         else predictRisk(csc, newdata = te, times = TIMES, cause = CAUSES[[cn]], product.limit = FALSE)
    out[[paste0("csc_", cn, "_60")]] <- p[, 1]; out[[paste0("csc_", cn, "_120")]] <- p[, 2]
  }
  out
}


# --- imputation inside each fold, then the models --------------------------------
done <- all(file.exists(file.path(out_dir, sprintf("oof_imp%02d.csv", 1:M))))
if (done) {
  say("all ", M, " imputations already done; delete data/v2_11_infold to rerun")
} else {
  res <- vector("list", M)
  for (k in 1:5) {
    t0 <- Sys.time()
    tr_rows <- which(df$fold != k); te_rows <- which(df$fold == k)

    # training part: as step 2, on the training rows only
    d_tr <- df[tr_rows, imp_vars]
    pred_tr <- make.predictorMatrix(d_tr)
    imp_tr <- mice(d_tr, m = M, maxit = MAXIT, method = meth_for(d_tr), predictorMatrix = pred_tr,
                   seed = SEED + k, printFlag = FALSE)

    # test part: imputation model fitted on the training rows only (ignore), with the
    # outcome left out as a predictor, so the test fold's outcomes play no part
    d_all <- df[c(tr_rows, te_rows), imp_vars]
    pred_te <- make.predictorMatrix(d_all)
    pred_te[, outcome_aux] <- 0
    ign <- c(rep(FALSE, length(tr_rows)), rep(TRUE, length(te_rows)))
    imp_te <- mice(d_all, m = M, maxit = MAXIT, method = meth_for(d_all), predictorMatrix = pred_te,
                   ignore = ign, seed = SEED + 100 + k, printFlag = FALSE)

    for (j in 1:M) {
      tr <- set_evf(finish(complete(imp_tr, j), tr_rows))
      te_full <- complete(imp_te, j)
      te <- set_evf(finish(te_full[(length(tr_rows) + 1):nrow(te_full), ], te_rows))
      stopifnot(!anyNA(tr[, preds]), !anyNA(te[, preds]))
      res[[j]] <- rbind(res[[j]], fit_and_predict(tr, te, j, k))
    }
    lg <- rbind(imp_tr$loggedEvents, imp_te$loggedEvents)
    say(sprintf("fold %d: imputed and fitted in %.1f min%s", k,
                as.numeric(difftime(Sys.time(), t0, units = "mins")),
                if (!is.null(lg) && nrow(lg)) paste0(" | mice logged ", nrow(lg), " events") else ""))
    save_report()
  }
  for (j in 1:M) {
    r <- res[[j]][match(df$SEQN, res[[j]]$SEQN), ]
    stopifnot(identical(r$SEQN, df$SEQN))
    write_csv(r, file.path(out_dir, sprintf("oof_imp%02d.csv", j)))
  }
  say("wrote oof_imp01.csv ... oof_imp", sprintf("%02d", M), ".csv to data/v2_11_infold")
}
say("\nnext: Rscript scripts/05_evaluate.R --reg-dir data/v2_11_infold --no-deephit --imps 1:", M,
    " --no-subgroups --out v2_05_evaluation_infold")
say("done | ", format(Sys.time(), "%Y-%m-%d %H:%M"))
save_report()
