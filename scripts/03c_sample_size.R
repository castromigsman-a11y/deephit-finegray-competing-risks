# step 3c - sample-size criteria of riley et al. (2020), registered in the
# models section and the tripod checklist (item 10)
#
# riley rd, ensor j, snell kie, et al. calculating the sample size required for
# developing a clinical prediction model. bmj 2020;368:m441. the survival
# formulas are those of pmsampsize (type = "s"), written out here so the script
# needs no extra package; if pmsampsize is installed the results are checked
# against it. one difference: for the maximum r-squared pmsampsize uses a
# notional cohort whose event count is rounded up to a whole number, while this
# script uses the actual events and n, so criterion 2 can differ by a few people.
#
# the criteria are for regression models, so they are calculated for fine-gray
# (linear, 26 parameters) and fine-gray + splines (32 parameters). they do not
# apply to deephit, whose weights far outnumber the events; the article says so.
#
# competing risks: there is no competing-risks version of the criteria, so each
# cause is treated as its own time-to-event outcome, with the other deaths
# censored (as in a cause-specific model). the event count, rate and r-squared
# are those of that cause.
#
# inputs per cause and development set:
#   P          number of regression parameters (columns of the model matrix)
#   R2_cs      anticipated cox-snell r-squared. two versions:
#                data:         apparent r-squared of a cause-specific cox model with
#                              the same terms (1 - exp(-LR/n)), times the
#                              van houwelingen shrinkage 1 + P / (n log(1 - R2_app)),
#                              mean over imputations 1-10 (riley et al. 2020, box 1)
#                conservative: 15% of the maximum r-squared, the default the
#                              paper suggests when nothing is known
#   rate       events per person-year
#   meanfup    mean follow-up in years
#   timepoint  10 years (5 years for the temporal training set)
#
# criteria (shrinkage target 0.9, optimism in nagelkerke r-squared 0.05,
# margin of error 0.05 for the overall risk at the time point):
#   1  n >= P / ((S - 1) log(1 - R2_cs / S)), S = 0.9
#   2  the same with S = R2_cs / (R2_cs + 0.05 max R2_cs),
#      max R2_cs = 1 - exp(2 lnL0 / n), lnL0 = E log(E / n) - E
#   3  95% ci of the cumulative incidence at the time point within 0.05, from the
#      poisson ci of the rate (reported at the available sample size). with
#      competing risks 1 - exp(-rate t) is the cause's net risk rather than its
#      cumulative incidence; the margin is far below 0.05 either way
#
# development sets: the full data (coefficient tables), the 5 training parts of
# the cross-validation (the models that are scored), and the temporal training
# set (cycles 2005-2010).
#
# usage (from the project folder, a few minutes on cpu):
#   Rscript scripts/03c_sample_size.R
#
# reads   data/nhanes_v2_imputed_stacked.csv, data/v2_cv_folds.csv
# writes  data/v2_03c_sample_size.csv, data/v2_03c_report.txt

suppressPackageStartupMessages({
  library(survival); library(splines); library(readr)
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
root <- if ("--root" %in% args) args[which(args == "--root") + 1] else find_root()
data_path <- if ("--data" %in% args) args[which(args == "--data") + 1] else
  file.path(root, "data", "nhanes_v2_imputed_stacked.csv")
v2_dir <- file.path(root, "data")

report <- character()
say <- function(...) { m <- paste0(...); cat(m, "\n"); report <<- c(report, m) }
say("03c_sample_size | ", format(Sys.time(), "%Y-%m-%d %H:%M"))

# model helpers from step 3 (fit_coxph with the registered convergence rule,
# spline_term with knots at the 10th/50th/90th percentiles of the fitting data)
src <- readLines(file.path(root, "scripts", "03_regression.R"))
eval(parse(text = src[grep("^# --- model helpers", src):(grep("^# --- 1. pipeline", src) - 1)]))

cont <- c("age", "poverty_ratio", "bmi", "systolic_bp", "diastolic_bp", "hba1c",
          "total_cholesterol", "hdl_cholesterol", "serum_creatinine", "serum_glucose")
preds <- c(cont, "sex", "alcohol_past_year", "hypertension", "chd", "stroke",
           "race_ethnicity", "education", "smoking_status", "diabetes")
spline_vars <- c("age", "systolic_bp", "bmi", "hba1c", "serum_creatinine", "serum_glucose")
CAUSES <- c(cv = 1, cancer = 2)
SHRINK <- 0.9; DELTA <- 0.05; MMOE <- 0.05


# --- data -------------------------------------------------------------------
all_df <- as.data.frame(read_csv(data_path, show_col_types = FALSE))
all_df$race_ethnicity <- factor(all_df$race_ethnicity,
  levels = c("NH White", "Mexican American", "Other Hispanic", "NH Black", "Other/Multi"))
all_df$education <- factor(all_df$education,
  levels = c("College+", "Some college", "High school/GED", "Less than HS"))
all_df$smoking_status <- factor(all_df$smoking_status, levels = c("Never", "Former", "Current"))
all_df$diabetes <- factor(all_df$diabetes, levels = c("No", "Borderline", "Yes"))
folds <- read_csv(file.path(v2_dir, "v2_cv_folds.csv"), show_col_types = FALSE)
# imputations 1-10, as in the main analysis (the file may hold 20 for step 7)
imps <- intersect(1:10, unique(all_df$.imp))
all_df <- all_df[all_df$.imp %in% imps, ]
say("imputations: ", length(imps), ", adults per imputation: ", sum(all_df$.imp == imps[1]))

# development sets, as row selections of one imputation (same people in all)
d1 <- all_df[all_df$.imp == imps[1], ]
stopifnot(identical(d1$SEQN, folds$SEQN))
SETS <- c(list(full = rep(TRUE, nrow(d1))),
          setNames(lapply(1:5, function(k) folds$fold != k), paste0("cv_train_", 1:5)),
          list(temporal_train = d1$cycle_start <= 2009))
TIMEPOINT <- c(full = 10, setNames(rep(10, 5), paste0("cv_train_", 1:5)), temporal_train = 5)


# --- riley et al. criteria (pmsampsize, type = "s") ---------------------------
crit_n <- function(P, R2, S) ceiling(P / ((S - 1) * log(1 - R2 / S)))
riley <- function(P, R2, n, E, pyears, timepoint) {
  rate <- E / pyears; meanfup <- pyears / n
  lnL0 <- E * log(E / n) - E
  maxR2 <- 1 - exp(2 * lnL0 / n)
  S2 <- R2 / (R2 + DELTA * maxR2)
  n1 <- crit_n(P, R2, SHRINK); n2 <- crit_n(P, R2, S2)
  # criterion 3 at the available n (pmsampsize reports it at max(n1, n2))
  ci3 <- function(nn) {
    py <- meanfup * nn
    ci <- 1 - exp(-(rate + c(0, 1.96) * sqrt(rate / py)) * timepoint)
    ci[2] - ci[1]
  }
  # shrinkage expected at the available n: criterion 1 solved for S
  S_avail <- uniroot(function(S) P / ((S - 1) * log(1 - R2 / S)) - n,
                     c(R2 + 1e-9, 1 - 1e-12), tol = 1e-12)$root
  data.frame(R2_cs = R2, max_R2_cs = maxR2, R2_nagelkerke = R2 / maxR2,
             S_available = S_avail, n_crit1 = n1, n_crit2 = n2, S_crit2 = S2, n_required = max(n1, n2),
             events_required = ceiling(max(n1, n2) * rate * meanfup),
             epp_required = max(n1, n2) * rate * meanfup / P,
             cuminc_t = 1 - exp(-rate * timepoint),
             moe_at_required = ci3(max(n1, n2)), moe_available = ci3(n),
             meets = n >= max(n1, n2) && ci3(n) <= MMOE)
}

# van houwelingen shrinkage from the apparent r-squared (riley et al. 2020,
# box 1): S = 1 + P / (n log(1 - R2_app)); used to correct R2_app for optimism
s_vh <- function(P, n, R2_app) 1 + P / (n * log(1 - R2_app))


# --- fits ---------------------------------------------------------------------
# cause-specific cox with the model's terms: lr statistic -> apparent r-squared
r2_app <- function(d, rhs, ev) {
  d$ev_k <- as.integer(d$event == ev)
  w <- NULL
  f <- withCallingHandlers(
    fit_coxph(as.formula(paste("Surv(followup_months, ev_k) ~", rhs)), d),
    warning = function(e) { w <<- conditionMessage(e); invokeRestart("muffleWarning") })
  if (!is.null(w)) say("  note: ", w, " (", attr(d, "label"), ")")
  if (is.null(f)) return(c(R2 = NA_real_, P = NA_real_))
  LR <- 2 * diff(f$loglik)
  c(R2 = 1 - exp(-LR / nrow(d)), P = length(coef(f)))
}

say("\n--- cause-specific cox fits, imputations ", paste(range(imps), collapse = "-"), " ---")
fits <- list()
for (m in imps) {
  d_m <- all_df[all_df$.imp == m, ]
  for (s in names(SETS)) {
    d <- d_m[SETS[[s]], ]
    rhs <- list(
      fg = paste(preds, collapse = " + "),
      fg_spline = paste(c(sapply(spline_vars, spline_term, train = d),
                          setdiff(preds, spline_vars)), collapse = " + "))
    for (mod in names(rhs)) for (cn in names(CAUSES)) {
      attr(d, "label") <- paste("imputation", m, s, mod, cn)
      r <- r2_app(d, rhs[[mod]], CAUSES[[cn]])
      fits[[length(fits) + 1]] <- data.frame(imp = m, set = s, model = mod, cause = cn,
                                             R2_app = r[["R2"]], P = r[["P"]], n = nrow(d))
    }
  }
  cat("  imputation", m, "done\n")
}
fits <- do.call(rbind, fits)
if (anyNA(fits$R2_app)) say("WARNING: ", sum(is.na(fits$R2_app)), " fits did not converge")


# --- criteria per development set, model and cause ---------------------------
res <- list()
for (s in names(SETS)) {
  d <- d1[SETS[[s]], ]
  n <- nrow(d); pyears <- sum(d$followup_years)
  for (mod in c("fg", "fg_spline")) for (cn in names(CAUSES)) {
    g <- fits[fits$set == s & fits$model == mod & fits$cause == cn, ]
    P <- unique(g$P); stopifnot(length(P) == 1)
    E <- sum(d$event == CAUSES[[cn]])
    R2_app <- mean(g$R2_app, na.rm = TRUE)
    S_app <- s_vh(P, n, R2_app)
    R2_data <- S_app * R2_app
    lnL0 <- E * log(E / n) - E; maxR2 <- 1 - exp(2 * lnL0 / n)
    for (sc in c("data", "conservative")) {
      R2 <- if (sc == "data") R2_data else 0.15 * maxR2
      r <- riley(P, R2, n, E, pyears, TIMEPOINT[[s]])
      res[[length(res) + 1]] <- data.frame(
        set = s, model = mod, cause = cn, scenario = sc, n = n, events = E,
        P = P, epp = E / P, rate_per_1000py = 1000 * E / pyears,
        meanfup_years = pyears / n, timepoint = TIMEPOINT[[s]],
        R2_app = R2_app, R2_app_min = min(g$R2_app), R2_app_max = max(g$R2_app),
        S_vh = S_app, r)
    }
  }
}
res <- do.call(rbind, res)
num <- vapply(res, is.numeric, logical(1))
res[num] <- lapply(res[num], function(x) signif(x, 6))
write_csv(res, file.path(v2_dir, "v2_03c_sample_size.csv"))


# --- check against pmsampsize, if it is installed -------------------------------
if (requireNamespace("pmsampsize", quietly = TRUE)) {
  say("\n--- check against pmsampsize ", as.character(packageVersion("pmsampsize")), " ---")
  bad <- 0
  for (i in seq_len(nrow(res))) {
    r <- res[i, ]
    ps <- suppressWarnings(utils::capture.output(x <- pmsampsize::pmsampsize(
      type = "s", csrsquared = r$R2_cs, parameters = r$P,
      rate = r$rate_per_1000py / 1000, timepoint = r$timepoint,
      meanfup = r$meanfup_years)))
    tab <- x$results_table
    got <- c(tab["Criteria 1", "Samp_size"], tab["Criteria 2", "Samp_size"])
    # criterion 1 must agree to the person. for criterion 2 pmsampsize rounds
    # the event count of a notional cohort up to a whole number, which moves the
    # maximum r-squared slightly; this script uses the actual E / n, so allow 1%
    if (abs(got[1] - r$n_crit1) > 1 || abs(got[2] - r$n_crit2) > 0.01 * r$n_crit2) bad <- bad + 1
  }
  say(if (bad == 0) "criteria 1 and 2 agree with pmsampsize (criterion 1 within 1, criterion 2 within 1%)"
      else paste("WARNING:", bad, "rows differ from pmsampsize"))
} else say("\n(pmsampsize not installed: check against it skipped)")


# --- report -------------------------------------------------------------------
say("\n--- summary ('data': r-squared estimated from the data; 'conservative': 15% of its maximum) ---")
show <- function(sets) {
  x <- res[res$set %in% sets, ]
  for (i in seq_len(nrow(x))) with(x[i, ], say(sprintf(
    "%-15s %-9s %-6s %-12s n %6d  E %4d  P %2d  EPP %5.1f  R2cs %.4f (Nagelkerke %.3f)  required n %6d (crit1 %d, crit2 %d)  EPP req %4.1f  S %.3f  moe %.4f  %s",
    set, model, cause, scenario, n, events, P, epp, R2_cs, R2_nagelkerke, n_required,
    n_crit1, n_crit2, epp_required, S_available, moe_available,
    ifelse(meets, "met", "NOT MET"))))
}
show(c("full", "temporal_train"))
cvr <- res[startsWith(res$set, "cv_train"), ]
say("\ncv training parts (5 per model, cause and scenario): smallest n ", min(cvr$n),
    ", fewest events ", {mn <- tapply(cvr$events, cvr$cause, min); paste(mn, names(mn), collapse = ", ")},
    "; all criteria met: ", all(cvr$meets))
worst <- cvr[order(cvr$n - cvr$n_required)[1], ]
say("tightest cv case: ", worst$set, " ", worst$model, " ", worst$cause, " ", worst$scenario,
    ", n ", worst$n, " vs required ", worst$n_required)
say("\nall development sets meet all criteria: ", all(res$meets))
writeLines(report, file.path(v2_dir, "v2_03c_report.txt"))
say("wrote v2_03c_sample_size.csv and v2_03c_report.txt")
