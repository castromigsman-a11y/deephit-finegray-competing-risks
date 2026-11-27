# step 7b - sensitivity analyses (registered), scored like the main analysis
#
#   complete_case  adults with no missing predictor, same folds; all models
#                  (deephit from 07a)
#   winsorised     continuous predictors clipped at the training part's 0.1st and
#                  99.9th percentiles; imputations 1-10; all models (deephit from 07a)
#   imp20          regression models over all 20 imputations (1-10 from step 3,
#                  11-20 fitted here); contrasts that do not involve deephit
#   age_only       fine-gray with a spline of age only, next to age + sex and
#                  fine-gray, to show how much of the performance age carries
#
# every analysis: 5-fold cv, marginal kaplan-meier censoring weights, ipa and
# time-dependent auc at 5 and 10 years, paired contrasts pooled with rubin's
# rules, the registered thresholds, and a column saying whether each contrast
# lands in the same class as in the main analysis.
#
# usage (from the project folder, after 07a; about 45 minutes on cpu):
#   Rscript scripts/07b_sensitivity.R
#   Rscript scripts/07b_sensitivity.R --only complete_case,age_only
# fitted predictions are cached, so a rerun only scores again.
#
# writes into data/v2_07_sensitivity/results/:
#   performance.csv, contrasts.csv (with same_class_as_main), v2_07b_report.txt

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
ONLY <- strsplit(argval("--only", "complete_case,winsorised,imp20,age_only"), ",")[[1]]
MAXIMP <- as.integer(argval("--max-imp", "20"))   # smoke tests only
data_dir <- file.path(root, "data")
sdir <- file.path(data_dir, "v2_07_sensitivity")
cache <- file.path(sdir, "regression"); out_dir <- file.path(sdir, "results")
dir.create(cache, showWarnings = FALSE, recursive = TRUE)
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

src <- readLines(file.path(root, "scripts", "03_regression.R"))
eval(parse(text = src[grep("^# --- model helpers", src):(grep("^# --- 1. pipeline", src) - 1)]))

report <- character()
say <- function(...) { m <- paste0(...); cat(m, "\n"); report <<- c(report, m) }
say("07b_sensitivity | ", format(Sys.time(), "%Y-%m-%d %H:%M"), " | ", paste(ONLY, collapse = ", "))

TIMES <- c(60, 120); CAUSES <- c(cv = 1, cancer = 2); THR <- c(AUC = 0.01, IPA = 0.01)
cont <- c("age", "poverty_ratio", "bmi", "systolic_bp", "diastolic_bp", "hba1c",
          "total_cholesterol", "hdl_cholesterol", "serum_creatinine", "serum_glucose")
preds <- c(cont, "sex", "alcohol_past_year", "hypertension", "chd", "stroke",
           "race_ethnicity", "education", "smoking_status", "diabetes")
spline_vars <- c("age", "systolic_bp", "bmi", "hba1c", "serum_creatinine", "serum_glucose")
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
  data.frame(h = "H5", model = "csc",       ref = "fg",        metric = "AUC"),
  data.frame(h = "age", model = "agesex",   ref = "ageonly",   metric = "IPA"),
  data.frame(h = "age", model = "agesex",   ref = "ageonly",   metric = "AUC"),
  data.frame(h = "age", model = "fg",       ref = "ageonly",   metric = "IPA"),
  data.frame(h = "age", model = "fg",       ref = "ageonly",   metric = "AUC"))

prep <- function(df) {
  df$race_ethnicity <- factor(df$race_ethnicity, levels = c("NH White", "Mexican American", "Other Hispanic", "NH Black", "Other/Multi"))
  df$education <- factor(df$education, levels = c("College+", "Some college", "High school/GED", "Less than HS"))
  df$smoking_status <- factor(df$smoking_status, levels = c("Never", "Former", "Current"))
  df$diabetes <- factor(df$diabetes, levels = c("No", "Borderline", "Yes"))
  set_evf(as.data.frame(df))
}
folds <- fread(file.path(data_dir, "v2_cv_folds.csv"))
stacked <- prep(fread(file.path(data_dir, "nhanes_v2_imputed_stacked.csv")))
get_imp <- function(m) { d <- stacked[stacked$.imp == m, ]; d$fold <- folds$fold[match(d$SEQN, folds$SEQN)]; d }

winsorise <- function(tr, te) {
  for (v in cont) {
    q <- quantile(tr[[v]], c(0.001, 0.999), names = FALSE)
    tr[[v]] <- pmin(pmax(tr[[v]], q[1]), q[2]); te[[v]] <- pmin(pmax(te[[v]], q[1]), q[2])
  }
  list(tr = tr, te = te)
}

# out-of-fold predictions of the regression models for one dataset
fit_cv <- function(d, models, wins = FALSE) {
  res <- list()
  for (k in 1:5) {
    tr <- d[d$fold != k, ]; te <- d[d$fold == k, ]
    if (wins) { w <- winsorise(tr, te); tr <- w$tr; te <- w$te }
    o <- data.frame(SEQN = te$SEQN, fold = k)
    rhs <- list(ageonly = spline_term("age", tr),
                agesex = paste(spline_term("age", tr), "+ sex"),
                fg = paste(preds, collapse = " + "),
                fg_spline = paste(c(sapply(spline_vars, spline_term, train = tr), setdiff(preds, spline_vars)), collapse = " + "))
    for (mod in intersect(models, names(rhs))) for (cn in names(CAUSES)) {
      p <- predict_fg(fit_fg(tr, rhs[[mod]], CAUSES[[cn]], preds), te, TIMES)
      o[[paste0(mod, "_", cn, "_60")]] <- p[, 1]; o[[paste0(mod, "_", cn, "_120")]] <- p[, 2]
    }
    if ("csc" %in% models) {
      csc <- CSC(as.formula(paste("Hist(followup_months, event) ~", rhs$fg)),
                 data = tr[, c("followup_months", "event", preds)], cause = 1)
      for (cn in names(CAUSES)) {
        p <- predictRisk(csc, newdata = te, times = TIMES, cause = CAUSES[[cn]], product.limit = FALSE)
        o[[paste0("csc_", cn, "_60")]] <- p[, 1]; o[[paste0("csc_", cn, "_120")]] <- p[, 2]
      }
    }
    res[[k]] <- o
  }
  r <- do.call(rbind, res)
  r[match(d$SEQN, r$SEQN), ]
}
cached <- function(name, f) {
  path <- file.path(cache, paste0(name, ".csv"))
  if (file.exists(path)) return(as.data.frame(fread(path)))
  t0 <- Sys.time(); r <- f(); fwrite(r, path)
  say(sprintf("  fitted %s (%.1f min)", name, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  r
}

# score one dataset: per-model metrics + the contrasts whose models are present
score <- function(p, d, models, analysis, m) {
  per <- list(); con <- list()
  for (cn in names(CAUSES)) for (t in TIMES) {
    pl <- setNames(lapply(models, function(mm) p[[paste0(mm, "_", cn, "_", t)]]), models)
    s <- Score(pl, formula = Hist(followup_months, event) ~ 1,
               data = data.frame(followup_months = d$followup_months, event = d$event),
               times = t, cause = CAUSES[[cn]], metrics = c("auc", "brier"), summary = "ipa",
               null.model = TRUE, contrasts = TRUE, se.fit = TRUE, conf.int = TRUE,
               cens.model = "km", conservative = TRUE, progress.bar = NULL)
    b <- as.data.frame(s$Brier$score); a <- as.data.frame(s$AUC$score)
    bnull <- b$Brier[b$model == "Null model"]
    bvn <- as.data.frame(s$Brier$contrasts); bvn <- bvn[bvn$reference == "Null model", ]
    for (mod in models) per[[length(per) + 1]] <- data.frame(analysis = analysis, imp = m, cause = cn, time = t,
      model = mod, metric = c("IPA", "AUC"), est = c(b$IPA[b$model == mod], a$AUC[a$model == mod]),
      se = c(bvn$se[bvn$model == mod] / bnull, a$se[a$model == mod]))
    bc <- as.data.frame(s$Brier$contrasts); ac <- as.data.frame(s$AUC$contrasts)
    gd <- function(tab, col, mod, ref) {
      r <- tab[tab$model == mod & tab$reference == ref, ]
      if (nrow(r)) return(c(r[[col]], r$se))
      r <- tab[tab$model == ref & tab$reference == mod, ]; c(-r[[col]], r$se)
    }
    for (i in seq_len(nrow(CONTRASTS))) {
      cc <- CONTRASTS[i, ]
      if (!(cc$model %in% models && cc$ref %in% models)) next
      x <- if (cc$metric == "AUC") gd(ac, "delta.AUC", cc$model, cc$ref) else gd(bc, "delta.Brier", cc$model, cc$ref)
      if (cc$metric == "IPA") x <- c(-x[1], x[2]) / bnull
      con[[length(con) + 1]] <- data.frame(analysis = analysis, imp = m, cause = cn, time = t, h = cc$h,
        model = cc$model, ref = cc$ref, metric = cc$metric, est = x[1], se = x[2])
    }
  }
  list(per = do.call(rbind, per), con = do.call(rbind, con))
}
add_dh <- function(p, analysis, m) {
  f <- file.path(sdir, "deephit", analysis, sprintf("pred_imp%02d.csv", m))
  dhp <- as.data.frame(fread(f)); dhp <- dhp[match(p$SEQN, dhp$SEQN), ]
  stopifnot(identical(dhp$SEQN, p$SEQN))
  cbind(p, dhp[, grep("^deephit_", names(dhp))])
}
main_oof <- function(m) {
  r <- as.data.frame(fread(file.path(data_dir, "v2_03_oof", sprintf("oof_imp%02d.csv", m))))
  r[match(folds$SEQN, r$SEQN), ]
}

PER <- list(); CON <- list()
keep <- function(x) { PER[[length(PER) + 1]] <<- x$per; CON[[length(CON) + 1]] <<- x$con }
REG <- c("agesex", "fg", "fg_spline", "csc")

if ("complete_case" %in% ONLY) {
  say("\n--- complete cases ---")
  pre <- prep(fread(file.path(data_dir, "nhanes_v2_preimpute.csv")))
  cc <- pre[complete.cases(pre[, preds]), ]
  cc$fold <- folds$fold[match(cc$SEQN, folds$SEQN)]
  say("adults: ", nrow(cc), " | events ", paste(names(table(cc$event)), table(cc$event), sep = "=", collapse = " "))
  p <- add_dh(cached("complete_case", function() fit_cv(cc, REG)), "complete_case", 1)
  keep(score(p, cc, c(REG, "deephit"), "complete_case", 1))
}
if ("winsorised" %in% ONLY) {
  say("\n--- winsorised predictors, imputations 1-10 ---")
  for (m in seq_len(min(10, MAXIMP))) {
    d <- get_imp(m)
    p <- add_dh(cached(sprintf("winsorised_imp%02d", m), function() fit_cv(d, REG, wins = TRUE)), "winsorised", m)
    keep(score(p, d, c(REG, "deephit"), "winsorised", m))
  }
}
if ("imp20" %in% ONLY) {
  say("\n--- regression models over 20 imputations ---")
  for (m in seq_len(min(20, MAXIMP))) {
    d <- get_imp(m)
    p <- if (m <= 10) main_oof(m) else cached(sprintf("imp%02d", m), function() fit_cv(d, REG))
    keep(score(p, d, REG, "imp20", m))
  }
}
# wolbers c-index (registered for the age-only analysis), written exactly as in
# step 5: marginal kaplan-meier censoring weights, ties counted as half
cindex_km <- function(pred, time, event, cause, tau) {
  f <- survfit(Surv(time, event == 0) ~ 1)
  G <- function(t, before = FALSE) { i <- findInterval(t, f$time, left.open = before); ifelse(i == 0, 1, f$surv[pmax(i, 1)]) }
  Gm <- G(time, before = TRUE)
  idx <- which(event == cause & time <= tau)
  num <- den <- 0
  for (i in idx) {
    A <- time > time[i]
    B <- time <= time[i] & event != 0 & event != cause
    wA <- 1 / (Gm[i] * G(rep(time[i], sum(A))))
    wA[!is.finite(wA)] <- 0
    wB <- 1 / (Gm[i] * Gm[B])
    q <- (pred[i] > pred) + 0.5 * (pred[i] == pred)
    num <- num + sum(wA * q[A]) + sum(wB * q[B])
    den <- den + sum(wA) + sum(wB)
  }
  num / den
}
main_c <- tryCatch(as.data.frame(fread(file.path(data_dir, "v2_05_evaluation_km", "per_imputation.csv"))),
                   error = function(e) NULL)
c_check <- numeric()

if ("age_only" %in% ONLY) {
  say("\n--- age only ---")
  for (m in seq_len(min(10, MAXIMP))) {
    d <- get_imp(m)
    p <- cached(sprintf("ageonly_imp%02d", m), function() fit_cv(d, "ageonly"))
    p <- cbind(p, main_oof(m)[, grep("^(agesex|fg)_(cv|cancer)_", names(main_oof(m)))])
    keep(score(p, d, c("ageonly", "agesex", "fg"), "age_only", m))
    for (cn in names(CAUSES)) for (t in TIMES) for (mod in c("ageonly", "agesex", "fg")) {
      ci <- cindex_km(p[[paste0(mod, "_", cn, "_", t)]], d$followup_months, d$event, CAUSES[[cn]], t)
      PER[[length(PER) + 1]] <- data.frame(analysis = "age_only", imp = m, cause = cn, time = t, model = mod,
                                            metric = "Cindex", est = ci, se = NA_real_)
      if (mod != "ageonly" && !is.null(main_c)) {
        ref <- main_c$est[main_c$imp == m & main_c$cause == cn & main_c$time == t & main_c$model == mod & main_c$metric == "Cindex"]
        if (length(ref)) c_check <- c(c_check, abs(ci - ref))
      }
    }
  }
}

if (length(c_check)) {
  say(sprintf("\nc-index check: age + sex and fine-gray reproduce step 5 within %.1e", max(c_check)))
  if (max(c_check) > 1e-8) stop("c-index here differs from step 5")
}
per <- do.call(rbind, PER); con <- do.call(rbind, CON)
rubin <- function(est, se) {
  M <- length(est); qbar <- mean(est)
  tv <- mean(se^2) + (1 + 1 / M) * ifelse(M > 1, var(est), 0)
  c(est = qbar, lower = qbar - 1.96 * sqrt(tv), upper = qbar + 1.96 * sqrt(tv), m = M)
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
perf <- pool_by(per, c("analysis", "model", "cause", "time", "metric"))
cp <- pool_by(con, c("analysis", "h", "model", "ref", "metric", "cause", "time"))
cp$class <- classify(cp$lower, cp$upper, THR[cp$metric])
mainc <- read_csv(file.path(data_dir, "v2_05_evaluation_km", "contrasts.csv"), show_col_types = FALSE)
mainc <- mainc[, c("h", "model", "ref", "metric", "cause", "time", "est", "class")]
names(mainc)[7:8] <- c("main_est", "main_class")
cp <- merge(cp, mainc, by = c("h", "model", "ref", "metric", "cause", "time"), all.x = TRUE)
cp$same_class_as_main <- ifelse(is.na(cp$main_class), NA, cp$class == cp$main_class)
cp <- cp[order(cp$analysis, cp$h, cp$cause, -cp$time), ]
write_csv(perf, file.path(out_dir, "performance.csv"))
write_csv(cp, file.path(out_dir, "contrasts.csv"))

say("\nsummary (10 years):")
for (a in unique(cp$analysis)) {
  x <- cp[cp$analysis == a & cp$time == 120 & !is.na(cp$same_class_as_main), ]
  say(sprintf("  %-14s %d of %d registered contrasts in the same class as the main analysis",
              a, sum(x$same_class_as_main), nrow(x)))
}
x <- cp[cp$time == 120 & cp$same_class_as_main %in% FALSE, ]
if (nrow(x)) {
  say("\ncontrasts that change class (10 y):")
  say(paste(capture.output(print(x[, c("analysis", "h", "cause", "model", "ref", "metric", "est", "lower", "upper", "class", "main_class")],
                                 row.names = FALSE, digits = 3)), collapse = "\n"))
}
ao <- perf[perf$analysis == "age_only" & perf$time == 120, c("model", "cause", "metric", "est", "lower", "upper")]
if (nrow(ao)) {
  say("\nage only vs age + sex vs fine-gray (10 y):")
  say(paste(capture.output(print(ao[order(ao$cause, ao$metric, ao$model), ], row.names = FALSE, digits = 3)), collapse = "\n"))
}
say("\ndone | ", format(Sys.time(), "%Y-%m-%d %H:%M"))
writeLines(report, file.path(out_dir, "v2_07b_report.txt"))
