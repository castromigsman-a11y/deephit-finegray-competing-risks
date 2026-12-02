# apply the published regression models to new people
#
# the models are the ones fitted on the full cohort in step 10 (10_reporting.R),
# pooled over 10 imputations, and stored in models/:
#   fine-gray (linear), fine-gray with splines, cause-specific cox
# they give the 5- and 10-year cumulative incidence (risk) of cardiovascular and
# cancer death. they were developed to compare methods in NHANES 2005-2018 and
# have not been validated elsewhere: they are not for clinical use.
#
# usage (from the project folder):
#   source("scripts/predict_models.R")
#   risk <- predict_models(newdata)      # one row per person, risks as proportions
#
# newdata needs these 19 columns, coded as in NHANES and in the article:
#   age (years, 18-80), sex (0 = female, 1 = male), poverty_ratio, bmi (kg/m2),
#   systolic_bp, diastolic_bp (mmHg), hba1c (%), total_cholesterol,
#   hdl_cholesterol, serum_glucose (mg/dL), serum_creatinine (mg/dL),
#   alcohol_past_year, hypertension, chd, stroke (0/1),
#   race_ethnicity ("NH White", "Mexican American", "Other Hispanic", "NH Black", "Other/Multi"),
#   education ("College+", "Some college", "High school/GED", "Less than HS"),
#   smoking_status ("Never", "Former", "Current"), diabetes ("No", "Borderline", "Yes")
# missing values must be filled in (imputed) first.

suppressPackageStartupMessages(library(splines))

.models_dir <- function() {
  cands <- c("models", file.path("..", "models"))
  f <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
  if (length(f) == 1) cands <- c(file.path(dirname(dirname(normalizePath(f))), "models"), cands)
  of <- tryCatch(sys.frame(1)$ofile, error = function(e) NULL)
  if (!is.null(of)) cands <- c(file.path(dirname(dirname(normalizePath(of))), "models"), cands)
  d <- cands[file.exists(file.path(cands, "formulas.txt"))][1]
  if (is.na(d)) stop("can't find the models/ folder; pass models_dir")
  d
}

predict_models <- function(newdata, times = c(60, 120), models_dir = .models_dir()) {
  rd <- function(f) read.csv(file.path(models_dir, f), stringsAsFactors = FALSE, check.names = FALSE)
  fml <- readLines(file.path(models_dir, "formulas.txt"))
  rhs <- setNames(sub("^[a-z_]+: ", "", fml), sub(":.*", "", fml))
  lev <- list(race_ethnicity = c("NH White", "Mexican American", "Other Hispanic", "NH Black", "Other/Multi"),
              education = c("College+", "Some college", "High school/GED", "Less than HS"),
              smoking_status = c("Never", "Former", "Current"),
              diabetes = c("No", "Borderline", "Yes"))
  nd <- as.data.frame(newdata)
  for (v in names(lev)) {
    if (any(!as.character(nd[[v]]) %in% lev[[v]])) stop("unknown level in ", v)
    nd[[v]] <- factor(as.character(nd[[v]]), levels = lev[[v]])
  }
  need <- c("age", "sex", "poverty_ratio", "bmi", "systolic_bp", "diastolic_bp", "hba1c",
            "total_cholesterol", "hdl_cholesterol", "serum_glucose", "serum_creatinine",
            "alcohol_past_year", "hypertension", "chd", "stroke", names(lev))
  miss <- setdiff(need, names(nd)); if (length(miss)) stop("missing columns: ", paste(miss, collapse = ", "))
  if (anyNA(nd[, need])) stop("newdata has missing values; impute them first")
  X <- function(r) {
    mm <- model.matrix(as.formula(paste("~", r)), nd)
    mm[, colnames(mm) != "(Intercept)", drop = FALSE]
  }
  lp_of <- function(Xm, g) drop(sweep(Xm[, g$term, drop = FALSE], 2, g$x_ref) %*% g$coef)
  out <- data.frame(row = seq_len(nrow(nd)))

  # fine-gray: F(t | x) = 1 - exp(-L_ref(t) * exp(lp))
  fc <- rd("fine_gray_coefficients.csv"); fb <- rd("fine_gray_baseline.csv")
  for (mod in c("fg", "fg_spline")) {
    Xm <- X(rhs[[mod]])
    for (cn in c("cv", "cancer")) {
      lp <- lp_of(Xm, fc[fc$model == mod & fc$cause == cn, ])
      for (t in times) {
        L <- fb$L_ref[fb$model == mod & fb$cause == cn & fb$time == t]
        if (!length(L)) stop("the fine-gray baseline is stored for 60 and 120 months only")
        out[[paste0(mod, "_", cn, "_", t)]] <- 1 - exp(-L * exp(lp))
      }
    }
  }

  # cause-specific cox: three cox models combined on the monthly grid
  # (follow-up is in whole months, so the baseline hazards jump only at months 1, 2, ...)
  cc <- rd("csc_coefficients.csv"); cb <- rd("csc_baseline_hazards.csv")
  if (any(times > max(cb$month))) stop("the cause-specific cox baseline is stored up to month ", max(cb$month))
  Xm <- X(rhs[["csc"]])
  H <- lapply(c("cv", "cancer", "other"), function(cn)
    outer(exp(lp_of(Xm, cc[cc$cause == cn, ])), cb[[paste0("H_ref_", cn)]]))
  # product-limit survival from all three causes, S(m-1) for m = 1, 2, ...
  Ht <- H[[1]] + H[[2]] + H[[3]]
  dHt <- Ht[, -1, drop = FALSE] - Ht[, -ncol(Ht), drop = FALSE]
  S_prev <- cbind(1, t(apply(1 - dHt, 1, cumprod)))[, seq_len(ncol(dHt)), drop = FALSE]
  for (k in 1:2) {
    dH <- H[[k]][, -1, drop = FALSE] - H[[k]][, -ncol(H[[k]]), drop = FALSE]
    Fk <- t(apply(S_prev * dH, 1, cumsum))
    for (t in times) out[[paste0("csc_", c("cv", "cancer")[k], "_", t)]] <- Fk[, t]
  }
  out$row <- NULL
  out
}
