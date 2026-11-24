# step 2 - multiple imputation on the rebuilt predictors
#
# same settings as the thesis (20 datasets, 10 iterations, seed 2024), but the
# methods are now set by hand instead of taken from the mice defaults:
#   continuous  -> pmm
#   binary      -> logreg (they are factors now, so no 0.5-type values)
#   categorical -> polyreg (race is complete, so in practice education,
#                  smoking and diabetes)
# outcome (event type), follow-up time and cycle go in as auxiliary predictors
# only. they are complete and never imputed.
#
# usage (from the repo root):
#   Rscript scripts/02_impute.R
# or in rstudio: source("<path>/scripts/02_impute.R")
# quick smoke test (2 datasets, 2 iterations, writes to a separate file):
#   Rscript scripts/02_impute.R data 2 2
#
# reads   <dir>/nhanes_v2_preimpute.csv          (from v2_01_prepare.py)
# writes  <dir>/nhanes_v2_imputed_stacked.csv    one block of rows per imputation, .imp = 1..20
#         <dir>/v2_02_mice_diagnostics.pdf       trace plots + observed vs imputed densities
#         <dir>/v2_02_report.txt                 methods, logged events, runtime

suppressPackageStartupMessages({
  library(mice)
  library(readr)
})

# default folder is <repo>/data, found from where this script lives
# (works with Rscript and with source() in rstudio), not from getwd()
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

args  <- commandArgs(trailingOnly = TRUE)
dir   <- if (length(args) >= 1) args[1] else file.path(root, "data")
M     <- if (length(args) >= 2) as.integer(args[2]) else 20
MAXIT <- if (length(args) >= 3) as.integer(args[3]) else 10
SEED  <- 2024
smoke <- M != 20 || MAXIT != 10

report <- character()
say <- function(...) {
  msg <- paste0(...)
  cat(msg, "\n")
  report <<- c(report, msg)
}

say("v2_02_impute | ", format(Sys.time(), "%Y-%m-%d %H:%M"),
    " | m = ", M, ", maxit = ", MAXIT, ", seed = ", SEED,
    if (smoke) " | SMOKE TEST" else "")

df <- read_csv(file.path(dir, "nhanes_v2_preimpute.csv"), show_col_types = FALSE)
say("loaded ", nrow(df), " rows")

continuous  <- c("age", "poverty_ratio", "bmi", "systolic_bp", "diastolic_bp",
                 "hba1c", "total_cholesterol", "hdl_cholesterol",
                 "serum_creatinine", "serum_glucose")
binary      <- c("sex", "alcohol_past_year", "hypertension", "chd", "stroke")
categorical <- c("race_ethnicity", "education", "smoking_status", "diabetes")
auxiliary   <- c("event_factor", "followup_months", "cycle")

# factor levels fixed here so the reference levels are the same everywhere
df$race_ethnicity <- factor(df$race_ethnicity,
  levels = c("NH White", "Mexican American", "Other Hispanic", "NH Black", "Other/Multi"))
df$education <- factor(df$education,
  levels = c("College+", "Some college", "High school/GED", "Less than HS"))
df$smoking_status <- factor(df$smoking_status, levels = c("Never", "Former", "Current"))
df$diabetes <- factor(df$diabetes, levels = c("No", "Borderline", "Yes"))
for (v in binary) df[[v]] <- factor(df[[v]], levels = c(0, 1))
df$event_factor <- factor(df$event)
df$cycle <- factor(df$cycle)

imp_df <- as.data.frame(df[, c(continuous, binary, categorical, auxiliary)])

# methods by hand. anything complete gets "" (not imputed)
meth <- setNames(rep("", ncol(imp_df)), names(imp_df))
meth[continuous]  <- "pmm"
meth[binary]      <- "logreg"
meth[categorical] <- "polyreg"
meth[auxiliary]   <- ""
complete_vars <- names(imp_df)[colSums(is.na(imp_df)) == 0]
meth[complete_vars] <- ""

pred <- make.predictorMatrix(imp_df)   # everything predicts everything else

say("\nmissing before imputation (%):")
miss <- round(colMeans(is.na(imp_df)) * 100, 1)
for (v in names(meth)) {
  say(sprintf("  %-20s %5.1f%%  -> %s", v, miss[v], ifelse(meth[v] == "", "(not imputed)", meth[v])))
}

say("\nrunning mice...")
t0 <- Sys.time()
imp <- mice(imp_df, m = M, maxit = MAXIT, method = meth,
            predictorMatrix = pred, seed = SEED, printFlag = TRUE)
mins <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
say(sprintf("done in %.1f minutes", mins))

logged <- imp$loggedEvents
if (is.null(logged) || nrow(logged) == 0) {
  say("no logged events")
} else {
  say("logged events (collinearity etc.):")
  say(paste(capture.output(print(logged)), collapse = "\n"))
}

# diagnostics. trace plots should look like noise with no trend; the density
# plots compare observed (blue) and imputed (red) values
pdf(file.path(dir, if (smoke) "v2_02_mice_diagnostics_SMOKE.pdf" else "v2_02_mice_diagnostics.pdf"),
    width = 12, height = 8)
imputed <- names(meth)[meth != ""]
print(plot(imp, imputed))
for (v in intersect(imputed, continuous)) {
  print(densityplot(imp, as.formula(paste("~", v))))
}
dev.off()

# stack. binary variables back to 0/1 numbers, ids and outcomes glued back on
long <- complete(imp, action = "long")
for (v in binary) long[[v]] <- as.integer(as.character(long[[v]]))
keep_from_df <- c("SEQN", "cycle", "cycle_start", "event", "followup_months",
                  "followup_years", "WTMEC2YR", "WTMEC_POOLED", "SDMVPSU", "SDMVSTRA")
ids <- as.data.frame(df[long$.id, keep_from_df])
ids$cycle <- as.character(ids$cycle)
preds <- long[, c(continuous, binary, categorical)]
stacked <- cbind(ids, preds, .imp = long$.imp)

stopifnot(nrow(stacked) == M * nrow(df),
          !anyNA(stacked[, c(continuous, binary, categorical)]))

out <- file.path(dir, if (smoke) "nhanes_v2_imputed_stacked_SMOKE.csv" else "nhanes_v2_imputed_stacked.csv")
write_csv(stacked, out)
say("\nwrote ", basename(out), ": ", nrow(stacked), " rows (", M, " x ", nrow(df), ")")

writeLines(report, file.path(dir, if (smoke) "v2_02_report_SMOKE.txt" else "v2_02_report.txt"))
