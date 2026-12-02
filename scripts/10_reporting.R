# step 10 - reporting additions for tripod+ai, NOT in the registered plan
#
# added after the tripod+ai check of the draft (december 2026). nothing here
# changes a registered result; it adds what a reader needs to use or judge the
# models.
#
#   model      the full fine-gray models (linear, and with splines), so anyone can
#              compute a person's 5- and 10-year risk (tripod+ai item 22). fitted
#              on the full cohort of each imputation, written relative to a
#              reference person:
#                F(t | x) = 1 - exp( -L_ref(t) * exp( sum_j b_j * (x_j - x_ref_j) ) )
#              b is the mean coefficient over the imputations (rubin's point
#              estimate), L_ref(t) the mean over imputations of the cumulative
#              subdistribution hazard of the reference person. for the spline
#              model x_j are the ns() basis columns, with knots fixed from
#              imputation 1 so every imputation has the same basis.
#              check: the pooled formula against the mean of the 10 per-imputation
#              models' predictions, on imputation 1.
#              the same for cause-specific cox: one cox model per cause (cv, cancer,
#              other), pooled coefficients and the reference person's cumulative
#              hazards on the monthly grid 0-120, combined into cifs with
#              product-limit survival (as riskRegression::predictRisk; checked
#              against it on imputation 1).
#              all model files are also written to models/ in the repository, and
#              scripts/predict_models.R applies them to new people.
#   subgroups  the subgroup results of step 5 with 95% cis (rubin's rules):
#              ipa (se from the paired contrast with the null model, as in step 5),
#              auc, o/e (se of log(o/e) from the aalen-johansen se of the observed
#              risk, the mean prediction treated as fixed; centred like step 5 on
#              the pooled observed risk / pooled mean prediction), and the paired
#              deephit - fine-gray differences in ipa and auc. exploratory: no
#              thresholds or verdicts.
#
# the characteristics of the temporal training and test sets need no model and
# are tabulated directly in 09_figures.py (table s18).
#
# usage (from the project folder):
#   Rscript scripts/10_reporting.R                       both parts
#   Rscript scripts/10_reporting.R --only model
#   Rscript scripts/10_reporting.R --only subgroups --imps 1:2      (quick look)
#   Rscript scripts/10_reporting.R --dh-dir data/v2_04_deephit_km_refit --out v2_10_reporting_refit
# runtime: model ~15 min, subgroups ~3 min
#
# reads   data/nhanes_v2_imputed_stacked.csv, data/v2_03_oof/, data/v2_04_deephit_km/
# writes  data/v2_10_reporting/:
#           model_coefficients.csv   pooled coefficient per model, cause and term
#           model_baseline.csv       reference person's cumulative hazard and risk at 60 and 120 months
#           model_reference.csv      the reference person
#           model_knots.csv          spline knots
#           model_check.csv          pooled formula vs mean of per-imputation predictions
#           csc_coefficients.csv, csc_baseline_hazards.csv, csc_check.csv
#         models/ (tracked): fine_gray_coefficients.csv, fine_gray_baseline.csv,
#           csc_coefficients.csv, csc_baseline_hazards.csv, reference_person.csv,
#           spline_knots.csv, formulas.txt
#           subgroups_ci.csv         subgroup estimates with 95% cis
#           subgroups_per_imputation.csv
#           v2_10_report.txt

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
root  <- argval("--root", root)
imps  <- eval(parse(text = argval("--imps", "1:10")))
parts <- strsplit(argval("--only", "model,subgroups"), ",")[[1]]
stopifnot(all(parts %in% c("model", "subgroups")))
dh_dir <- argval("--dh-dir", file.path(root, "data", "v2_04_deephit_km"))
if (!grepl("^(/|[A-Za-z]:)", dh_dir)) dh_dir <- file.path(root, dh_dir)
v2_dir  <- file.path(root, "data")
out_dir <- file.path(v2_dir, argval("--out", "v2_10_reporting"))
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

TIMES  <- c(60, 120)
CAUSES <- c(cv = 1, cancer = 2)
MODELS <- c("agesex", "fg", "fg_spline", "csc", "deephit")

report <- character()
say <- function(...) { msg <- paste0(...); cat(msg, "\n"); report <<- c(report, msg) }
save_report <- function() writeLines(report, file.path(out_dir, "v2_10_report.txt"))
say("v2_10_reporting | ", format(Sys.time(), "%Y-%m-%d %H:%M"), " | imputations ",
    paste(range(imps), collapse = "-"), " | parts: ", paste(parts, collapse = ", "))

rubin <- function(est, se) {
  M <- length(est); qbar <- mean(est)
  tv <- mean(se^2) + (1 + 1 / M) * ifelse(M > 1, var(est), 0)
  c(est = qbar, se = sqrt(tv), lower = qbar - 1.96 * sqrt(tv), upper = qbar + 1.96 * sqrt(tv))
}

stacked <- as.data.frame(fread(file.path(v2_dir, "nhanes_v2_imputed_stacked.csv")))
stacked <- stacked[stacked$.imp %in% imps, ]


# --- model: full fine-gray specification -------------------------------------
if ("model" %in% parts) {
  say("\n--- model: full fine-gray specification ---")
  t0 <- Sys.time()
  # same coding as step 3
  stacked$race_ethnicity <- factor(stacked$race_ethnicity,
    levels = c("NH White", "Mexican American", "Other Hispanic", "NH Black", "Other/Multi"))
  stacked$education <- factor(stacked$education,
    levels = c("College+", "Some college", "High school/GED", "Less than HS"))
  stacked$smoking_status <- factor(stacked$smoking_status, levels = c("Never", "Former", "Current"))
  stacked$diabetes <- factor(stacked$diabetes, levels = c("No", "Borderline", "Yes"))
  stacked$evf <- factor(stacked$event, levels = 0:3, labels = c("censor", "cv", "cancer", "other"))

  cont <- c("age", "poverty_ratio", "bmi", "systolic_bp", "diastolic_bp", "hba1c",
            "total_cholesterol", "hdl_cholesterol", "serum_creatinine", "serum_glucose")
  bin  <- c("sex", "alcohol_past_year", "hypertension", "chd", "stroke")
  cat_ <- c("race_ethnicity", "education", "smoking_status", "diabetes")
  preds <- c(cont, bin, cat_)
  spline_vars <- c("age", "systolic_bp", "bmi", "hba1c", "serum_creatinine", "serum_glucose")

  # reference person: round values near the cohort centre, reference categories
  ref <- data.frame(age = 50, poverty_ratio = 2, bmi = 28, systolic_bp = 120, diastolic_bp = 70,
                    hba1c = 5.5, total_cholesterol = 190, hdl_cholesterol = 50,
                    serum_creatinine = 0.9, serum_glucose = 100,
                    sex = 0, alcohol_past_year = 1, hypertension = 0, chd = 0, stroke = 0,
                    race_ethnicity = factor("NH White", levels(stacked$race_ethnicity)),
                    education = factor("College+", levels(stacked$education)),
                    smoking_status = factor("Never", levels(stacked$smoking_status)),
                    diabetes = factor("No", levels(stacked$diabetes)))

  # knots fixed from imputation 1 (10th, 50th, 90th percentile), as in step 3
  d_first <- stacked[stacked$.imp == min(imps), ]
  knots <- t(sapply(spline_vars, function(v) quantile(d_first[[v]], c(0.1, 0.5, 0.9), names = FALSE)))
  spl <- function(v) sprintf("ns(%s, knots = %.10g, Boundary.knots = c(%.10g, %.10g))",
                             v, knots[v, 2], knots[v, 1], knots[v, 3])
  RHS <- list(fg = paste(preds, collapse = " + "),
              fg_spline = paste(c(sapply(spline_vars, spl), setdiff(preds, spline_vars)), collapse = " + "))

  fit_fg <- function(d, rhs, cause) {
    dd <- d[, c("followup_months", "evf", preds)]
    fgd <- finegray(Surv(followup_months, evf) ~ ., data = dd, etype = levels(d$evf)[cause + 1])
    fgd$.w <- fgd$fgwt
    for (it in c(20, 40)) {
      f <- tryCatch(coxph(as.formula(paste("Surv(fgstart, fgstop, fgstatus) ~", rhs)), data = fgd,
                          weights = .w, iter.max = it, model = TRUE), error = function(e) NULL)
      if (!is.null(f) && f$iter < it && all(is.finite(coef(f)))) return(f)
    }
    NULL
  }
  H0_at <- function(fit, times) {
    bh <- basehaz(fit, centered = FALSE)
    sapply(times, function(t) { i <- which(bh$time <= t); if (length(i)) bh$hazard[max(i)] else 0 })
  }
  design <- function(fit, newdata) {
    tt <- delete.response(terms(fit))
    mm <- model.matrix(tt, model.frame(tt, newdata, xlev = fit$xlevels), xlev = fit$xlevels)
    mm[, names(coef(fit)), drop = FALSE]
  }

  coefs <- list(); base_l <- list(); pred_sum <- list()
  for (m in imps) {
    d <- stacked[stacked$.imp == m, ]
    for (mod in names(RHS)) for (cn in names(CAUSES)) {
      f <- fit_fg(d, RHS[[mod]], CAUSES[[cn]])
      if (is.null(f)) { say("!! imputation ", m, " ", mod, " ", cn, ": did not converge"); next }
      b <- coef(f)
      x_ref <- design(f, ref)[1, ]
      L_ref <- H0_at(f, TIMES) * exp(sum(b * x_ref))
      coefs[[length(coefs) + 1]] <- data.frame(imp = m, model = mod, cause = cn, term = names(b),
                                               coef = b, var = diag(vcov(f)), x_ref = x_ref)
      base_l[[length(base_l) + 1]] <- data.frame(imp = m, model = mod, cause = cn, time = TIMES, L_ref = L_ref)
      # this imputation's own predictions for the people of imputation 1 (for the check)
      X1 <- design(f, d_first)
      key <- paste(mod, cn)
      p_m <- 1 - exp(-outer(exp(drop(X1 %*% b)), H0_at(f, TIMES)))
      pred_sum[[key]] <- if (is.null(pred_sum[[key]])) p_m else pred_sum[[key]] + p_m
    }
    say(sprintf("imputation %d done (%.1f min)", m, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  }
  coefs <- do.call(rbind, coefs); base_l <- do.call(rbind, base_l)

  pc <- do.call(rbind, lapply(split(coefs, list(coefs$model, coefs$cause, coefs$term), drop = TRUE), function(g) {
    M <- nrow(g); qbar <- mean(g$coef)
    se <- sqrt(mean(g$var) + (1 + 1 / M) * ifelse(M > 1, var(g$coef), 0))
    data.frame(model = g$model[1], cause = g$cause[1], term = g$term[1], m = M,
               coef = qbar, se = se, x_ref = g$x_ref[1])
  }))
  # keep the model's own term order
  ord <- unique(coefs[, c("model", "cause", "term")]); ord$o <- seq_len(nrow(ord))
  pc <- merge(pc, ord, by = c("model", "cause", "term")); pc <- pc[order(pc$o), ]; pc$o <- NULL
  pb <- aggregate(L_ref ~ model + cause + time, base_l, mean)
  pb$risk_ref <- 1 - exp(-pb$L_ref)
  pb$L_ref_sd_between <- aggregate(L_ref ~ model + cause + time, base_l, sd)$L_ref

  # check: pooled formula vs the mean of the per-imputation predictions, imputation 1 people
  chk <- list()
  for (mod in names(RHS)) for (cn in names(CAUSES)) {
    g <- pc[pc$model == mod & pc$cause == cn, ]
    f1 <- fit_fg(d_first, RHS[[mod]], CAUSES[[cn]])          # only for its design matrix
    X1 <- design(f1, d_first)[, g$term, drop = FALSE]
    lp <- drop(sweep(X1, 2, g$x_ref) %*% g$coef)
    for (t in TIMES) {
      Lr <- pb$L_ref[pb$model == mod & pb$cause == cn & pb$time == t]
      p_pool <- 1 - exp(-Lr * exp(lp))
      p_mean <- pred_sum[[paste(mod, cn)]][, which(TIMES == t)] / length(imps)
      chk[[length(chk) + 1]] <- data.frame(model = mod, cause = cn, time = t,
        mean_abs_diff_pp = 100 * mean(abs(p_pool - p_mean)), max_abs_diff_pp = 100 * max(abs(p_pool - p_mean)),
        mean_risk_pooled = 100 * mean(p_pool), mean_risk_per_imp = 100 * mean(p_mean))
    }
  }
  chk <- do.call(rbind, chk)

  refl <- data.frame(variable = names(ref), value = sapply(ref, as.character))
  kn <- data.frame(variable = spline_vars, boundary_lower = knots[, 1], interior = knots[, 2],
                   boundary_upper = knots[, 3])
  write_csv(pc, file.path(out_dir, "model_coefficients.csv"))
  write_csv(pb, file.path(out_dir, "model_baseline.csv"))
  write_csv(refl, file.path(out_dir, "model_reference.csv"))
  write_csv(kn, file.path(out_dir, "model_knots.csv"))
  write_csv(chk, file.path(out_dir, "model_check.csv"))

  say("\nreference person's risk (%), pooled:")
  say(paste(capture.output(print(transform(pb[, c("model", "cause", "time")], risk_ref_pct = round(100 * pb$risk_ref, 3)),
                                 row.names = FALSE)), collapse = "\n"))
  say("\ncheck, pooled formula vs mean of per-imputation predictions (percentage points):")
  say(paste(capture.output(print(chk, row.names = FALSE, digits = 3)), collapse = "\n"))

  # worked example for the article: linear fine-gray, one made-up person
  ex <- ref; ex$age <- 65; ex$sex <- 1; ex$systolic_bp <- 140; ex$smoking_status[1] <- "Current"
  say("\nworked example (linear fine-gray): 65-year-old man, systolic bp 140, current smoker, otherwise the reference person")
  for (cn in names(CAUSES)) {
    g <- pc[pc$model == "fg" & pc$cause == cn, ]
    f1 <- fit_fg(d_first, RHS$fg, CAUSES[[cn]])
    xe <- design(f1, ex)[1, g$term]
    lp <- sum(g$coef * (xe - g$x_ref))
    for (t in TIMES) {
      Lr <- pb$L_ref[pb$model == "fg" & pb$cause == cn & pb$time == t]
      say(sprintf("  %-6s %3d m: linear predictor %+.3f, risk %.2f%% (reference person %.2f%%)",
                  cn, t, lp, 100 * (1 - exp(-Lr * exp(lp))), 100 * (1 - exp(-Lr))))
    }
  }
  save_report()

  # --- cause-specific cox: three cox models (cv, cancer, other) combined into cifs
  # follow-up is in whole months, so every baseline hazard jumps only at months
  # 1, 2, ...; on that grid the cif is exact:
  #   H_k(m | x) = H_ref,k(m) * exp(lp_k(x) - lp_k(ref))
  #   dH_k(m) = H_k(m | x) - H_k(m-1 | x),   S(m) = prod_{j<=m} (1 - sum_k dH_k(j))
  #   F_k(t | x) = sum_{m=1..t} S(m-1) * dH_k(m)
  # (product-limit survival: the same estimator as riskRegression::predictRisk for
  # a CSC fit, which step 3 used; checked below)
  say("\n--- cause-specific cox: full specification ---")
  t0 <- Sys.time()
  GRID <- 0:max(TIMES)
  KS <- c(cv = 1, cancer = 2, other = 3)
  fit_cox <- function(d, ev) {
    d$ev_k <- as.integer(d$event == ev)
    for (it in c(20, 40)) {
      f <- tryCatch(coxph(as.formula(paste("Surv(followup_months, ev_k) ~", RHS$fg)), data = d,
                          iter.max = it, model = TRUE), error = function(e) NULL)
      if (!is.null(f) && f$iter < it && all(is.finite(coef(f)))) return(f)
    }
    NULL
  }
  H0_grid <- function(fit) {           # cumulative baseline hazard at months 0..120, covariates 0
    bh <- basehaz(fit, centered = FALSE)
    stepfun(bh$time, c(0, bh$hazard))(GRID)
  }
  csc_cif <- function(H, times) {      # H: list of 3 matrices (people x GRID); returns cv, cancer
    Htot <- H[[1]] + H[[2]] + H[[3]]
    dHt <- Htot[, -1, drop = FALSE] - Htot[, -ncol(Htot), drop = FALSE]
    S_prev <- cbind(1, t(apply(1 - dHt, 1, cumprod)))[, seq_len(ncol(dHt)), drop = FALSE]   # S(m-1), m = 1..120
    lapply(1:2, function(k) {
      dH <- H[[k]][, -1, drop = FALSE] - H[[k]][, -ncol(H[[k]]), drop = FALSE]
      Fk <- t(apply(S_prev * dH, 1, cumsum))
      Fk[, times, drop = FALSE]
    })
  }
  ccoefs <- list(); cbase <- list(); csum <- NULL; c_first <- NULL
  for (m in imps) {
    d <- stacked[stacked$.imp == m, ]
    H1 <- list()
    for (cn in names(KS)) {
      f <- fit_cox(d, KS[[cn]])
      if (is.null(f)) stop("cause-specific cox did not converge: imputation ", m, ", ", cn)
      b <- coef(f); x_ref <- design(f, ref)[1, ]
      Href <- H0_grid(f) * exp(sum(b * x_ref))
      ccoefs[[length(ccoefs) + 1]] <- data.frame(imp = m, model = "csc", cause = cn, term = names(b),
                                                 coef = b, var = diag(vcov(f)), x_ref = x_ref)
      cbase[[length(cbase) + 1]] <- data.frame(imp = m, cause = cn, month = GRID, H_ref = Href)
      lp <- drop(sweep(design(f, d_first), 2, x_ref) %*% b)
      H1[[cn]] <- outer(exp(lp), Href)
    }
    p_m <- csc_cif(H1, TIMES)
    csum <- if (is.null(csum)) p_m else Map(`+`, csum, p_m)
    if (m == min(imps)) c_first <- p_m
    rm(H1); gc(verbose = FALSE)
    say(sprintf("imputation %d done (%.1f min)", m, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  }
  ccoefs <- do.call(rbind, ccoefs); cbase <- do.call(rbind, cbase)
  cpc <- do.call(rbind, lapply(split(ccoefs, list(ccoefs$cause, ccoefs$term), drop = TRUE), function(g) {
    M <- nrow(g); qbar <- mean(g$coef)
    se <- sqrt(mean(g$var) + (1 + 1 / M) * ifelse(M > 1, var(g$coef), 0))
    data.frame(model = "csc", cause = g$cause[1], term = g$term[1], m = M, coef = qbar, se = se,
               x_ref = g$x_ref[1])
  }))
  ord <- unique(ccoefs[, c("cause", "term")]); ord$o <- seq_len(nrow(ord))
  cpc <- merge(cpc, ord, by = c("cause", "term")); cpc <- cpc[order(cpc$o), c("model", "cause", "term", "m", "coef", "se", "x_ref")]
  cpb <- aggregate(H_ref ~ cause + month, cbase, mean)
  cpb <- reshape(cpb, idvar = "month", timevar = "cause", direction = "wide")
  names(cpb) <- sub("^H_ref\\.", "H_ref_", names(cpb))
  cpb <- cpb[order(cpb$month), c("month", "H_ref_cv", "H_ref_cancer", "H_ref_other")]

  # pooled specification applied to imputation 1 people
  Hp <- list()
  for (cn in names(KS)) {
    g <- cpc[cpc$cause == cn, ]
    f1 <- fit_cox(d_first, KS[[cn]])
    lp <- drop(sweep(design(f1, d_first)[, g$term, drop = FALSE], 2, g$x_ref) %*% g$coef)
    Hp[[cn]] <- outer(exp(lp), cpb[[paste0("H_ref_", cn)]])
  }
  p_pool <- csc_cif(Hp, TIMES); rm(Hp)
  # check 1: the formula against riskRegression's own predictions, imputation 1, 2,000 people
  set.seed(2024)
  sm <- sample(nrow(d_first), 2000)
  dd <- d_first[, c("followup_months", "event", preds)]
  csc_rr <- CSC(as.formula(paste("Hist(followup_months, event) ~", RHS$fg)), data = dd)
  cchk <- list()
  for (k in 1:2) for (j in seq_along(TIMES)) {
    rr <- as.numeric(predictRisk(csc_rr, newdata = dd[sm, ], times = TIMES[j], cause = k))
    p_mean <- csum[[k]][, j] / length(imps)
    cchk[[length(cchk) + 1]] <- data.frame(cause = names(KS)[k], time = TIMES[j],
      formula_vs_riskRegression_max_pp = 100 * max(abs(c_first[[k]][sm, j] - rr)),
      pooled_vs_mean_of_imps_mean_pp = 100 * mean(abs(p_pool[[k]][, j] - p_mean)),
      pooled_vs_mean_of_imps_max_pp = 100 * max(abs(p_pool[[k]][, j] - p_mean)),
      mean_risk_pooled = 100 * mean(p_pool[[k]][, j]))
  }
  cchk <- do.call(rbind, cchk)
  write_csv(cpc, file.path(out_dir, "csc_coefficients.csv"))
  write_csv(cpb, file.path(out_dir, "csc_baseline_hazards.csv"))
  write_csv(cchk, file.path(out_dir, "csc_check.csv"))
  say("check (percentage points): imputation-1 formula vs riskRegression::predictRisk, and pooled vs mean of imputations")
  say(paste(capture.output(print(cchk, row.names = FALSE, digits = 3)), collapse = "\n"))
  # reference person's risk
  Hr <- lapply(names(KS), function(cn) matrix(cpb[[paste0("H_ref_", cn)]], nrow = 1))
  rr_ref <- csc_cif(Hr, TIMES)
  say(sprintf("reference person's risk: cv %.3f%% / %.3f%%, cancer %.3f%% / %.3f%% (5 / 10 years)",
              100 * rr_ref[[1]][1], 100 * rr_ref[[1]][2], 100 * rr_ref[[2]][1], 100 * rr_ref[[2]][2]))

  # --- the published models, for applying them (models/ in the repository) -----
  mdir <- file.path(root, "models")
  dir.create(mdir, showWarnings = FALSE)
  write_csv(pc, file.path(mdir, "fine_gray_coefficients.csv"))
  write_csv(pb[, c("model", "cause", "time", "L_ref", "risk_ref")], file.path(mdir, "fine_gray_baseline.csv"))
  write_csv(cpc, file.path(mdir, "csc_coefficients.csv"))
  write_csv(cpb, file.path(mdir, "csc_baseline_hazards.csv"))
  write_csv(refl, file.path(mdir, "reference_person.csv"))
  write_csv(kn, file.path(mdir, "spline_knots.csv"))
  writeLines(c(paste("fg:", RHS$fg), paste("fg_spline:", RHS$fg_spline), paste("csc:", RHS$fg)),
             file.path(mdir, "formulas.txt"))
  say("wrote the model files to models/ (apply them with scripts/predict_models.R)")
  save_report()
}


# --- subgroups with confidence intervals ------------------------------------
if ("subgroups" %in% parts) {
  say("\n--- subgroups with 95% cis ---")
  say("deephit predictions from ", sub(paste0("^", root, "/?"), "", dh_dir))
  t0 <- Sys.time()
  base <- as.data.table(stacked[stacked$.imp == min(imps),
                               c("SEQN", "followup_months", "event", "age", "sex", "race_ethnicity")])
  base[, age_group := cut(age, c(-Inf, 49.999, 64.999, Inf), labels = c("<50", "50-64", "65+"))]
  base[, sex := factor(sex, 0:1, c("Female", "Male"))]
  load_preds <- function(m) {
    reg <- fread(file.path(v2_dir, "v2_03_oof", sprintf("oof_imp%02d.csv", m)))
    dh  <- fread(file.path(dh_dir, sprintf("oof_imp%02d.csv", m)))
    p <- merge(reg, dh[, !c("imp", "fold")], by = "SEQN")
    p <- p[match(base$SEQN, p$SEQN)]
    stopifnot(identical(p$SEQN, base$SEQN))
    p
  }
  pcol <- function(model, cause, t) paste0(model, "_", cause, "_", t)

  rows <- list()
  for (m in imps) {
    p <- load_preds(m)
    for (v in c("sex", "age_group", "race_ethnicity")) for (lev in sort(unique(as.character(base[[v]])))) {
      idx <- which(as.character(base[[v]]) == lev)
      d <- data.frame(base[idx]); pp <- p[idx]
      aj <- prodlim(Hist(followup_months, event) ~ 1, data = d)
      for (cn in names(CAUSES)) for (t in TIMES) {
        preds_l <- setNames(lapply(MODELS, function(mm) pp[[pcol(mm, cn, t)]]), MODELS)
        s <- tryCatch(Score(preds_l, formula = Hist(followup_months, event) ~ 1, data = d, times = t,
                            cause = CAUSES[[cn]], metrics = c("auc", "brier"), summary = "ipa",
                            null.model = TRUE, contrasts = TRUE, se.fit = TRUE, conf.int = TRUE,
                            cens.model = "km", conservative = TRUE, progress.bar = NULL),
                      error = function(e) NULL)
        if (is.null(s)) { say("!! no score: imp ", m, " ", v, "=", lev, " ", cn, " ", t); next }
        b <- as.data.frame(s$Brier$score); a <- as.data.frame(s$AUC$score)
        bc <- as.data.frame(s$Brier$contrasts); ac <- as.data.frame(s$AUC$contrasts)
        bnull <- b$Brier[b$model == "Null model"]
        bvn <- bc[bc$reference == "Null model", ]
        so <- summary(aj, times = t, cause = CAUSES[[cn]], surv = FALSE)
        so <- as.data.frame(if (is.list(so) && !is.data.frame(so)) so[[1]] else so)
        obs <- so$cuminc[1]; obs_se <- so$se.cuminc[1]
        ev <- sum(d$event == CAUSES[[cn]] & d$followup_months <= t)
        for (mm in MODELS) {
          mp <- mean(pp[[pcol(mm, cn, t)]])
          rows[[length(rows) + 1]] <- data.frame(imp = m, subgroup = v, level = lev, n = length(idx),
            events = ev, cause = cn, time = t, model = mm,
            metric = c("IPA", "AUC", "logOE"),
            est = c(b$IPA[b$model == mm], a$AUC[a$model == mm], log(obs / mp)),
            se = c(bvn$se[bvn$model == mm] / bnull, a$se[a$model == mm], obs_se / obs),
            obs = c(NA, NA, obs), mean_pred = c(NA, NA, mp))
        }
        # paired differences, deephit minus fine-gray
        r1 <- bc[bc$model == "deephit" & bc$reference == "fg", ]
        if (!nrow(r1)) { r1 <- bc[bc$model == "fg" & bc$reference == "deephit", ]; r1$delta.Brier <- -r1$delta.Brier }
        r2 <- ac[ac$model == "deephit" & ac$reference == "fg", ]
        if (!nrow(r2)) { r2 <- ac[ac$model == "fg" & ac$reference == "deephit", ]; r2$delta.AUC <- -r2$delta.AUC }
        rows[[length(rows) + 1]] <- data.frame(imp = m, subgroup = v, level = lev, n = length(idx),
          events = ev, cause = cn, time = t, model = "deephit - fg",
          metric = c("IPA", "AUC"),
          est = c(-r1$delta.Brier / bnull, r2$delta.AUC), se = c(r1$se / bnull, r2$se),
          obs = NA, mean_pred = NA)
      }
    }
    say(sprintf("imputation %d done (%.1f min)", m, as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  }
  sgi <- do.call(rbind, rows)
  write_csv(sgi, file.path(out_dir, "subgroups_per_imputation.csv"))
  keys <- c("subgroup", "level", "n", "events", "cause", "time", "model", "metric")
  sgp <- do.call(rbind, lapply(split(sgi, sgi[, keys], drop = TRUE), function(g) {
    r <- rubin(g$est, g$se)
    # o/e: centred, as in step 5, on observed risk / mean prediction pooled over
    # imputations (not the mean of the log ratios); the rubin se is kept
    if (g$metric[1] == "logOE") {
      ctr <- log(mean(g$obs) / mean(g$mean_pred))
      r[c("est", "lower", "upper")] <- ctr + c(0, -1.96, 1.96) * r[["se"]]
    }
    cbind(g[1, keys], t(r), m = nrow(g))
  }))
  # o/e back from the log scale
  oe <- sgp$metric == "logOE"
  sgp[oe, c("est", "lower", "upper")] <- exp(sgp[oe, c("est", "lower", "upper")])
  sgp$se[oe] <- NA
  sgp$metric[oe] <- "OE"
  sgp <- sgp[order(sgp$cause, -sgp$time, sgp$subgroup, sgp$level, sgp$model, sgp$metric), ]
  rownames(sgp) <- NULL
  write_csv(sgp, file.path(out_dir, "subgroups_ci.csv"))

  say("\ndeephit - fine-gray by subgroup, 10 years:")
  x <- sgp[sgp$model == "deephit - fg" & sgp$time == 120, c("cause", "subgroup", "level", "events", "metric", "est", "lower", "upper")]
  say(paste(capture.output(print(x, row.names = FALSE, digits = 3)), collapse = "\n"))
  say(sprintf("subgroups done (%.1f min)", as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  save_report()
}

say("\ndone | ", format(Sys.time(), "%Y-%m-%d %H:%M"))
save_report()
