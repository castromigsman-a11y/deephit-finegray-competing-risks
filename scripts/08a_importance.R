# step 8a - feature importance, regression part (registered: interpretability)
#
# everything on imputation 1, same 5 folds as the main analysis.
#
#   1. refits age + sex, fine-gray, fine-gray + splines and cause-specific cox on
#      each training part and checks the test-fold predictions against step 3
#   2. censoring weights for the 10-year brier score (marginal kaplan-meier, the
#      same weights riskRegression::Score uses; checked against Score here)
#   3. permutation importance: each predictor shuffled within the test fold,
#      5 repeats; the one-hot columns of a categorical move together because the
#      factor is shuffled; hba1c + glucose are also shuffled jointly ("glycaemia").
#      importance = increase in 10-year ipcw brier. the shuffles are written to a
#      file so deephit (step 8b) gets exactly the same ones
#   4. exports fine-gray and cause-specific cox (coefficients, baseline hazards) so
#      step 8b can run KernelSHAP on all three models with one implementation
#
# usage (from the project folder; about 20 minutes on cpu):
#   Rscript scripts/08a_importance.R
# then, on the gpu machine:
#   python scripts/08b_importance.py
#
# writes into data/v2_08_importance/:
#   permutations.csv, ipcw_weights_120.csv, permutation_regression.csv,
#   reference_predictions.csv, models/{fg_coef,fg_H0,csc_coef,csc_h0}.csv,
#   v2_08a_report.txt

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
data_dir <- file.path(root, "data")
out_dir <- file.path(data_dir, "v2_08_importance")
dir.create(file.path(out_dir, "models"), showWarnings = FALSE, recursive = TRUE)

src <- readLines(file.path(root, "scripts", "03_regression.R"))
eval(parse(text = src[grep("^# --- model helpers", src):(grep("^# --- 1. pipeline", src) - 1)]))

report <- character()
say <- function(...) { m <- paste0(...); cat(m, "\n"); report <<- c(report, m) }
say("08a_importance | ", format(Sys.time(), "%Y-%m-%d %H:%M"))

T10 <- 120; CAUSES <- c(cv = 1, cancer = 2); N_REP <- 5; SEED <- 2024
cont <- c("age", "poverty_ratio", "bmi", "systolic_bp", "diastolic_bp", "hba1c",
          "total_cholesterol", "hdl_cholesterol", "serum_creatinine", "serum_glucose")
preds <- c(cont, "sex", "alcohol_past_year", "hypertension", "chd", "stroke",
           "race_ethnicity", "education", "smoking_status", "diabetes")
spline_vars <- c("age", "systolic_bp", "bmi", "hba1c", "serum_creatinine", "serum_glucose")
GROUPS <- c(setNames(as.list(preds), preds), list(glycaemia = c("hba1c", "serum_glucose")))
MODELS <- c("agesex", "fg", "fg_spline", "csc")

prep <- function(df) {
  df$race_ethnicity <- factor(df$race_ethnicity, levels = c("NH White", "Mexican American", "Other Hispanic", "NH Black", "Other/Multi"))
  df$education <- factor(df$education, levels = c("College+", "Some college", "High school/GED", "Less than HS"))
  df$smoking_status <- factor(df$smoking_status, levels = c("Never", "Former", "Current"))
  df$diabetes <- factor(df$diabetes, levels = c("No", "Borderline", "Yes"))
  set_evf(as.data.frame(df))
}
folds <- fread(file.path(data_dir, "v2_cv_folds.csv"))
stacked <- fread(file.path(data_dir, "nhanes_v2_imputed_stacked.csv"))
d <- prep(stacked[stacked$.imp == 1, ]); rm(stacked)
stopifnot(identical(d$SEQN, folds$SEQN))
d$fold <- folds$fold
n <- nrow(d)
say("imputation 1: ", n, " adults")

# --- 1. fits -------------------------------------------------------------------
say("\n--- 1. fits on each training part ---")
fits <- list()
for (k in 1:5) {
  tr <- d[d$fold != k, ]
  rhs <- list(agesex = paste(spline_term("age", tr), "+ sex"),
              fg = paste(preds, collapse = " + "),
              fg_spline = paste(c(sapply(spline_vars, spline_term, train = tr), setdiff(preds, spline_vars)), collapse = " + "))
  f <- list()
  for (mod in names(rhs)) f[[mod]] <- lapply(CAUSES, function(c) fit_fg(tr, rhs[[mod]], c, preds))
  f$csc <- CSC(as.formula(paste("Hist(followup_months, event) ~", rhs$fg)),
               data = tr[, c("followup_months", "event", preds)], cause = 1)
  fits[[k]] <- f
}
predict_model <- function(f, mod, nd, cn) {
  if (mod == "csc") as.numeric(predictRisk(f$csc, newdata = nd, times = T10, cause = CAUSES[[cn]], product.limit = FALSE))
  else as.numeric(predict_fg(f[[mod]][[cn]], nd, T10))
}
oof <- as.data.frame(fread(file.path(data_dir, "v2_03_oof", "oof_imp01.csv")))
oof <- oof[match(d$SEQN, oof$SEQN), ]
base <- matrix(NA_real_, n, length(MODELS) * 2,
               dimnames = list(NULL, as.vector(outer(MODELS, names(CAUSES), paste, sep = "_"))))
for (k in 1:5) {
  i <- which(d$fold == k)
  for (mod in MODELS) for (cn in names(CAUSES)) base[i, paste(mod, cn, sep = "_")] <- predict_model(fits[[k]], mod, d[i, ], cn)
}
for (col in colnames(base)) {
  dif <- max(abs(base[, col] - oof[[paste0(col, "_120")]]))
  say(sprintf("  %-17s max difference from step 3: %.1e", col, dif))
  if (dif > 1e-8) stop("refit differs from step 3 for ", col)
}

# --- 2. ipcw weights at 10 years -------------------------------------------------
say("\n--- 2. censoring weights at 10 years ---")
G <- prodlim(Hist(followup_months, status) ~ 1, data = data.frame(followup_months = d$followup_months, status = as.integer(d$event > 0)), reverse = TRUE)
G_t <- as.numeric(predict(G, times = T10))
# censoring survival just before each person's own time (left limit). predict()
# on prodlim returns values in sorted-time order, so go through the unique times
ut_all <- sort(unique(d$followup_months))
G_Ti <- as.numeric(predict(G, times = ut_all - 1e-8))[match(d$followup_months, ut_all)]
w <- ifelse(d$followup_months <= T10 & d$event > 0, 1 / G_Ti, ifelse(d$followup_months > T10, 1 / G_t, 0))
y <- sapply(CAUSES, function(c) as.numeric(d$followup_months <= T10 & d$event == c))
brier <- function(p, cn) mean(w * (y[, cn] - p)^2)
sc <- Score(list(fg = base[, "fg_cv"]), formula = Hist(followup_months, event) ~ 1,
            data = data.frame(followup_months = d$followup_months, event = d$event),
            times = T10, cause = 1, metrics = "brier", null.model = TRUE, se.fit = FALSE,
            cens.model = "km", progress.bar = NULL)
bs <- as.data.frame(sc$Brier$score)
dif <- abs(bs$Brier[bs$model == "fg"] - brier(base[, "fg_cv"], "cv"))
say(sprintf("  brier from these weights vs riskRegression::Score: difference %.1e", dif))
if (dif > 1e-10) stop("ipcw weights do not reproduce Score")
null_brier <- sapply(names(CAUSES), function(cn) {
  s <- Score(list(x = base[, paste0("fg_", cn)]), formula = Hist(followup_months, event) ~ 1,
             data = data.frame(followup_months = d$followup_months, event = d$event),
             times = T10, cause = CAUSES[[cn]], metrics = "brier", null.model = TRUE,
             se.fit = FALSE, cens.model = "km", progress.bar = NULL)
  b <- as.data.frame(s$Brier$score); b$Brier[b$model == "Null model"]
})
say(sprintf("  sum of weights %.0f (n = %d); null-model brier cv %.5f, cancer %.5f",
            sum(w), n, null_brier["cv"], null_brier["cancer"]))
fwrite(data.frame(SEQN = d$SEQN, fold = d$fold, w = w, y_cv = y[, "cv"], y_cancer = y[, "cancer"],
                  null_brier_cv = null_brier["cv"], null_brier_cancer = null_brier["cancer"]),
       file.path(out_dir, "ipcw_weights_120.csv"))
ref <- data.frame(SEQN = d$SEQN, fold = d$fold, base)
fwrite(ref, file.path(out_dir, "reference_predictions.csv"))

# --- 3. permutation importance ---------------------------------------------------
say("\n--- 3. permutation importance (", length(GROUPS), " groups x ", N_REP, " repeats) ---")
set.seed(SEED)
perm <- data.frame(SEQN = d$SEQN, fold = d$fold)
for (g in names(GROUPS)) for (r in 1:N_REP) {
  donor <- seq_len(n)
  for (k in 1:5) { i <- which(d$fold == k); donor[i] <- i[sample.int(length(i))] }
  perm[[sprintf("%s__r%d", g, r)]] <- d$SEQN[donor]
}
fwrite(perm, file.path(out_dir, "permutations.csv"))
res <- list(); t0 <- Sys.time()
for (g in names(GROUPS)) {
  for (r in 1:N_REP) {
    donor <- match(perm[[sprintf("%s__r%d", g, r)]], d$SEQN)
    dp <- d; dp[, GROUPS[[g]]] <- d[donor, GROUPS[[g]]]
    pp <- base
    for (k in 1:5) {
      i <- which(d$fold == k)
      for (mod in MODELS) {
        if (mod == "agesex" && !any(GROUPS[[g]] %in% c("age", "sex"))) next
        for (cn in names(CAUSES)) pp[i, paste(mod, cn, sep = "_")] <- predict_model(fits[[k]], mod, dp[i, ], cn)
      }
    }
    for (mod in MODELS) for (cn in names(CAUSES)) {
      col <- paste(mod, cn, sep = "_")
      res[[length(res) + 1]] <- data.frame(model = mod, cause = cn, group = g, rep = r,
        brier_base = brier(base[, col], cn), brier_perm = brier(pp[, col], cn), null_brier = null_brier[[cn]])
    }
  }
  say(sprintf("  %-18s done (%.1f min so far)", g, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
}
res <- do.call(rbind, res)
res$increase <- res$brier_perm - res$brier_base
fwrite(res, file.path(out_dir, "permutation_regression.csv"))

agg <- aggregate(increase ~ model + cause + group, res, mean)
agg$ipa_points <- 100 * agg$increase / null_brier[agg$cause]
for (cn in names(CAUSES)) {
  x <- agg[agg$cause == cn & agg$model == "fg", ]
  x <- x[order(-x$increase), ]
  say(sprintf("\nfine-gray, %s death: increase in 10-year brier when shuffled (top 8, in ipa points)", cn))
  say(paste(sprintf("  %-18s %6.2f", x$group[1:8], x$ipa_points[1:8]), collapse = "\n"))
}

# --- 4. export for KernelSHAP ------------------------------------------------------
say("\n--- 4. export fine-gray and cause-specific cox ---")
fg_coef <- fg_H0 <- csc_coef <- csc_h0 <- list()
for (k in 1:5) {
  for (cn in names(CAUSES)) {
    f <- fits[[k]]$fg[[cn]]
    fg_coef[[length(fg_coef) + 1]] <- data.frame(fold = k, cause = cn, term = names(coef(f)), coef = unname(coef(f)))
    fg_H0[[length(fg_H0) + 1]] <- data.frame(fold = k, cause = cn, H0_120 = H0_at(f, T10))
  }
  tr <- d[d$fold != k, ]
  ut <- sort(unique(tr$followup_months[tr$event > 0 & tr$followup_months <= T10]))
  h0 <- data.frame(fold = k, time = ut)
  for (c in 1:3) {
    m <- fits[[k]]$csc$models[[c]]
    csc_coef[[length(csc_coef) + 1]] <- data.frame(fold = k, cause = c, term = names(coef(m)), coef = unname(coef(m)))
    bh <- basehaz(m, centered = FALSE)
    jump <- diff(c(0, bh$hazard))
    h0[[paste0("h0_", c)]] <- 0
    j <- match(bh$time, ut)
    h0[[paste0("h0_", c)]][j[!is.na(j)]] <- jump[!is.na(j)]
  }
  csc_h0[[k]] <- h0
}
fwrite(do.call(rbind, fg_coef), file.path(out_dir, "models", "fg_coef.csv"))
fwrite(do.call(rbind, fg_H0), file.path(out_dir, "models", "fg_H0.csv"))
fwrite(do.call(rbind, csc_coef), file.path(out_dir, "models", "csc_coef.csv"))
fwrite(do.call(rbind, csc_h0), file.path(out_dir, "models", "csc_h0.csv"))
say("  written to data/v2_08_importance/models/ (step 8b checks them against reference_predictions.csv)")

say("\ndone | ", format(Sys.time(), "%Y-%m-%d %H:%M"))
writeLines(report, file.path(out_dir, "v2_08a_report.txt"))
