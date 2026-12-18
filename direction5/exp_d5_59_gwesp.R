# ergm_gwesp.R - exp_d5_59: curved ERGM (edges + GWESP + GWDEGREE) fit and five-metric band scoring.
# Usage: Rscript exp_d5_59_gwesp.R [n_graphs] [smoke]
suppressMessages({library(ergm); library(network); library(igraph); library(intergraph)})

args <- commandArgs(trailingOnly=TRUE)
NG <- ifelse(length(args) >= 1, as.integer(args[1]), 20)
SMOKE <- length(args) >= 2 && args[2] == "smoke"
RES <- "results"
NSIM <- ifelse(SMOKE, 5, 30)
MAXIT <- ifelse(SMOKE, 8, 40)
EPS <- c(C=0.05, L=0.30, Q=0.05, lam2=0.03, r=0.05)
BANDS <- c(1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)

metrics5 <- function(g) {
  if (!is_connected(g)) return(NULL)
  Lm <- laplacian_matrix(g, normalized=TRUE)
  ev <- sort(eigen(as.matrix(Lm), symmetric=TRUE, only.values=TRUE)$values)
  comm <- cluster_fast_greedy(g)
  c(C=transitivity(g, type="localaverage", isolates="zero"),
    L=mean_distance(g), Q=modularity(comm), lam2=ev[2],
    r=assortativity_degree(g))
}

rows <- list()
for (i in 1:NG) {
  f <- file.path(RES, sprintf("exp_d5_59_gwesp_g%d.csv", i))
  if (file.exists(f)) { rows[[i]] <- read.csv(f); next }
  set.seed(100 + i)
  g0 <- sample_smallworld(1, 200, 3, p=runif(1, 0.05, 0.30))
  tgt <- metrics5(g0)
  if (is.null(tgt)) next
  net <- asNetwork(g0)
  t0 <- Sys.time()
  fit <- tryCatch(
    ergm(net ~ edges + gwesp(0.5, fixed=TRUE) + gwdegree(0.5, fixed=TRUE),
         control=control.ergm(MCMLE.maxit=MAXIT, MCMC.samplesize=ifelse(SMOKE, 512, 4096), seed=1)),
    error=function(e) e)
  fit_secs <- as.numeric(difftime(Sys.time(), t0, units="secs"))
  if (inherits(fit, "error") || any(is.na(coef(fit)))) {
    df <- data.frame(graph=i, status="FIT_FAIL", msg=substr(as.character(
      if (inherits(fit, "error")) conditionMessage(fit) else "NA coef"), 1, 120),
      fit_secs=round(fit_secs, 1))
    write.csv(df, f, row.names=FALSE); rows[[i]] <- df
    cat(sprintf("[g%d] FIT_FAIL (%.0fs)\n", i, fit_secs)); next
  }
  sims <- tryCatch(simulate(fit, nsim=NSIM, control=control.simulate.ergm(MCMC.burnin=20000), seed=2),
                   error=function(e) NULL)
  if (is.null(sims)) {
    df <- data.frame(graph=i, status="SIM_FAIL", msg="simulate error", fit_secs=round(fit_secs, 1))
    write.csv(df, f, row.names=FALSE); rows[[i]] <- df; next
  }
  eobs <- network.edgecount(net)
  esim <- sapply(sims, network.edgecount)
  degen <- mean(esim) < 0.5 * eobs || mean(esim) > 2 * eobs
  sat <- matrix(0, nrow=NSIM, ncol=length(BANDS))
  Ws <- rep(NA_real_, NSIM)
  for (s in 1:NSIM) {
    gi <- asIgraph(sims[[s]])
    m <- metrics5(as_undirected(simplify(gi)))
    if (is.null(m) || any(is.na(m))) next
    W <- max(abs(m - tgt) / EPS)
    Ws[s] <- W
    sat[s, ] <- as.integer(W <= BANDS)
  }
  df <- data.frame(graph=i, status=ifelse(degen, "DEGENERATE", "OK"),
                   msg=sprintf("edges obs=%d sim_mean=%.0f", eobs, mean(esim)),
                   fit_secs=round(fit_secs, 1), W_min=round(min(Ws, na.rm=TRUE), 3))
  for (b in seq_along(BANDS)) df[[sprintf("sat_u%g", BANDS[b])]] <- round(100 * mean(sat[, b], na.rm=TRUE), 1)
  write.csv(df, f, row.names=FALSE); rows[[i]] <- df
  cat(sprintf("[g%d] %s W_min=%.2f sat_u1.0=%.0f%% (%.0fs)\n", i, df$status, df$W_min, df$sat_u1, fit_secs))
}

all <- do.call(rbind, lapply(rows, function(r) { r[setdiff(c("graph","status","msg","fit_secs","W_min",
  sprintf("sat_u%g", BANDS)), names(r))] <- NA; r[c("graph","status","msg","fit_secs","W_min", sprintf("sat_u%g", BANDS))] }))
sfx <- ifelse(SMOKE, "_smoke", "")
write.csv(all, file.path(RES, paste0("exp_d5_59_gwesp_summary", sfx, ".csv")), row.names=FALSE)

ok <- sum(all$status == "OK", na.rm=TRUE); dg <- sum(all$status == "DEGENERATE", na.rm=TRUE)
ff <- sum(all$status %in% c("FIT_FAIL", "SIM_FAIL"), na.rm=TRUE)
if (!SMOKE) file.create(file.path(RES, "exp_d5_59_gwesp.DONE"))
cat("ok/degen/fail =", ok, dg, ff, "\n")
