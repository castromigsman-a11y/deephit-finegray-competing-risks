# step 3b - where did the three v2_03 warnings come from, and do they matter?
#
# the v2_03 run gave, over its ~550 cox fits:
#   1x "Loglik converged before variable 9; coefficient may be infinite"
#   2x "Estimated risk outside the range [0,1]" from the cause-specific cox predictions
# this script does NOT compute any performance numbers. it only:
#   a) counts predictions outside [0, 1] in every out-of-fold file
#   b) refits the fine-gray and cause-specific cox models fold by fold (no
#      predictions) and reports which fit gives the "infinite coefficient"
#      warning, with that coefficient and its standard error
#   c) for that fold, lists the people whose predictions are most extreme
#
# usage (from the project folder, about 15 minutes):
#   Rscript scripts/03b_check_warnings.R
# writes data/v2_03b_warnings.txt

suppressPackageStartupMessages({
  library(survival); library(splines); library(prodlim); library(riskRegression); library(readr)
})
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
v2_dir <- file.path(root, "data")

out <- character()
say <- function(...) { m <- paste0(...); cat(m, "\n"); out <<- c(out, m) }

# reuse the helpers from v2_03 so the fits are identical
src <- readLines(file.path(root, "scripts", "03_regression.R"))
eval(parse(text = src[grep("^# --- model helpers", src):(grep("^# --- 1. pipeline", src) - 1)]))

# a) out-of-range predictions
say("a) predictions outside [0, 1] in v2_03_oof:")
any_bad <- FALSE
for (m in 1:10) {
  o <- read_csv(file.path(v2_dir, "v2_03_oof", sprintf("oof_imp%02d.csv", m)), show_col_types = FALSE)
  for (cl in names(o)[-(1:3)]) {
    bad <- which(o[[cl]] < 0 | o[[cl]] > 1 | is.na(o[[cl]]))
    if (length(bad)) {
      any_bad <- TRUE
      say(sprintf("   imp %d  %-20s %d people, values %s", m, cl, length(bad),
                  paste(signif(o[[cl]][head(bad, 5)], 4), collapse = ", ")))
    }
  }
}
if (!any_bad) say("   none")

# b) refit to find the warning
all_df <- as.data.frame(read_csv(file.path(v2_dir, "nhanes_v2_imputed_stacked.csv"), show_col_types = FALSE))
all_df$race_ethnicity <- factor(all_df$race_ethnicity, levels = c("NH White", "Mexican American", "Other Hispanic", "NH Black", "Other/Multi"))
all_df$education <- factor(all_df$education, levels = c("College+", "Some college", "High school/GED", "Less than HS"))
all_df$smoking_status <- factor(all_df$smoking_status, levels = c("Never", "Former", "Current"))
all_df$diabetes <- factor(all_df$diabetes, levels = c("No", "Borderline", "Yes"))
all_df <- set_evf(all_df)
folds <- read_csv(file.path(v2_dir, "v2_cv_folds.csv"), show_col_types = FALSE)
cont <- c("age", "poverty_ratio", "bmi", "systolic_bp", "diastolic_bp", "hba1c",
          "total_cholesterol", "hdl_cholesterol", "serum_creatinine", "serum_glucose")
preds <- c(cont, "sex", "alcohol_past_year", "hypertension", "chd", "stroke",
           "race_ethnicity", "education", "smoking_status", "diabetes")
sv <- c("age", "systolic_bp", "bmi", "hba1c", "serum_creatinine", "serum_glucose")

catch <- function(expr) {
  w <- character()
  v <- withCallingHandlers(expr, warning = function(x) { w <<- c(w, conditionMessage(x)); invokeRestart("muffleWarning") })
  list(value = v, warnings = unique(w))
}

say("\nb) refits with warnings:")
found <- list()
for (m in 1:10) {
  d <- all_df[all_df$.imp == m, ]; d$fold <- folds$fold
  for (k in 1:5) {
    tr <- d[d$fold != k, ]
    rhs <- list(agesex = paste(spline_term("age", tr), "+ sex"),
                fg = paste(preds, collapse = " + "),
                fg_spline = paste(c(sapply(sv, spline_term, train = tr), setdiff(preds, sv)), collapse = " + "))
    for (mod in names(rhs)) for (cause in 1:2) {
      r <- catch(fit_fg(tr, rhs[[mod]], cause, preds))
      if (length(r$warnings)) {
        b <- coef(r$value); se <- sqrt(diag(vcov(r$value)))
        j <- which.max(se)   # the term with the largest se
        say(sprintf("   imp %d fold %d %s cause %d: %s", m, k, mod, cause, paste(r$warnings, collapse = "; ")))
        say(sprintf("      largest-se term: %s  coef %.3f  se %.3f", names(b)[j], b[j], se[j]))
        found[[length(found) + 1]] <- list(m = m, k = k, mod = mod, cause = cause)
      }
    }
    r <- catch(CSC(as.formula(paste("Hist(followup_months, event) ~", paste(preds, collapse = " + "))),
                   data = tr[, c("followup_months", "event", preds)], cause = 1))
    if (length(r$warnings)) say(sprintf("   imp %d fold %d csc: %s", m, k, paste(r$warnings, collapse = "; ")))
  }
  cat("imputation", m, "checked\n")
}
if (!length(found)) say("   no fine-gray warnings in the cv fits (so it came from the full-data or ph-check fits)")

# c) the people behind it
for (f in found) {
  o <- read_csv(file.path(v2_dir, "v2_03_oof", sprintf("oof_imp%02d.csv", f$m)), show_col_types = FALSE)
  cn <- c("cv", "cancer")[f$cause]
  d <- all_df[all_df$.imp == f$m, ]
  x <- merge(o[o$fold == f$k, c("SEQN", paste0(f$mod, "_", cn, "_120"), paste0("fg_", cn, "_120"))],
             d[, c("SEQN", "age", "serum_creatinine", "event", "followup_months")], by = "SEQN")
  names(x)[2:3] <- c("this_model", "fg_linear")
  x$ratio <- x$this_model / x$fg_linear
  say(sprintf("\nc) imp %d fold %d %s %s: 10-y predictions furthest from linear fine-gray", f$m, f$k, f$mod, cn))
  say(paste(capture.output(print(head(x[order(-abs(log(x$ratio))), ], 10), row.names = FALSE, digits = 3)), collapse = "\n"))
  say(sprintf("   people with predictions more than 2x away from linear fine-gray: %d of %d",
              sum(abs(log(x$ratio)) > log(2)), nrow(x)))
}

writeLines(out, file.path(v2_dir, "v2_03b_warnings.txt"))
