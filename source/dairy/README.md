# GDT weighted VAR forecasts (December 2026)

Scripts and runs for forecasting GDT prices of all five products with weighted VARs. Run every command from the repository root. Options are environment variables placed before `julia`.

The scripts are in source/dairy/. Each run prints its tables, saved with `| tee data/dairy-var/<output>` under the output names below. The runs also write bulky .jls files to temp/dairy/, which git ignores. The diagnostic scripts stay in temp/dairy/checks/, also untracked.

## gdt-var-forecast.jl (current setup, 21 Dec)

This script uses every fortnightly auction from Sept-10 to May-26 (378 auctions) with a 25/25/50 design. It fits weighted VAR(1) and VAR(2) models, weighting the VAR's own observations, which are pairs for the VAR(1) and triples for the VAR(2). The weightings are equal (the plain VAR), windowing, smoothing, WPF11, WPF22 and, with `DLBA=yes`, DLBA W2.

Each horizon is scored by the squared L2 error in $/t at that horizon only, and reported as root mean squared error with the plain VAR(1) = 100. Every method is tuned on all past forecasts that have ended, taking the middle of ties. On log prices, the forecast price is the mean over trajectories driven by the fit's weighted one-step innovations.

Options:

| Option | Values (default first) | Meaning |
|---|---|---|
| MODEL | logs, prices | VARs on log prices, or on prices in $1,000/t |
| HORIZONS | "2 12 24 36 48 60 72" | Auctions ahead (two a month), so 1, 6, 12, ..., 36 months |
| RANGES | per model | Ends of the 30-value λ lists of VAR(1) WPF11, VAR(1) WPF22, VAR(2) WPF11, VAR(2) WPF22. Logs: 1 1e3 1e5 1e7 1e2 1e3 1e4 1e6. Prices: 1 1e3 1e4 1e6 10 1e3 1e3 1e5. Each list also has 0 and ∞ |
| COSTS | raw, scaled | scaled divides each WPF cost matrix by its median before tuning starts |
| STABLE | yes, no, both | yes stops a value whose fit is explosive at that date from being picked there |
| SE | none, seasons | Standard errors over 2,000 resamples of the test seasons |
| TESTS | simple, all | all adds Diebold-Mariano and season t statistics to the simple paired t |
| DLBA | no, yes | Adds DLBA W2 to the VAR(1): Wp_DRO_weights (ρ/ε in 0 and 1e-4 to 1) with the W2-DRO regression (radius 0 and 1e-2 to 10 on logs, 1e-1 to 100 on prices), tuned together. Needs COPT, and uses 8 extra processes for the Ipopt weights (filter their banners with `grep -v "From worker"`) |
| OUT | from MODEL and DLBA | Name added to the .jls file |

Runs:

| Run | Command | Output |
|---|---|---|
| First version: WPF11 1–1e3, WPF22 1e5–1e7 for both VARs, season standard errors | `OUT=first-wpf11-1-1e3-wpf22-1e5-1e7 RANGES="1 1e3 1e5 1e7 1 1e3 1e5 1e7" HORIZONS="2 6 12 16 20 24 28 32 36 40 48 72" STABLE=no SE=seasons julia -t 16 source/dairy/gdt-var-forecast.jl` | out-gdt-var-forecast-first-wpf11-1-1e3-wpf22-1e5-1e7.txt |
| Scaled costs, one list 100–3e4 | `OUT=scaled-100-3e4 COSTS=scaled RANGES="100 3e4 100 3e4 100 3e4 100 3e4" STABLE=both SE=seasons TESTS=all julia -t 16 source/dairy/gdt-var-forecast.jl` | out-gdt-var-forecast-scaled-100-3e4.txt |
| Scaled costs, WPF11 1e2–1e4, WPF22 1e3–1e4 | `OUT=scaled COSTS=scaled RANGES="1e2 1e4 1e3 1e4 1e2 1e4 1e3 1e4" julia -t 16 source/dairy/gdt-var-forecast.jl` | out-gdt-var-forecast-scaled.txt |
| Raw costs, a power-of-ten range per WPF and VAR, log prices | `julia -t 16 source/dairy/gdt-var-forecast.jl` | out-gdt-var-forecast.txt |
| Same on prices | `MODEL=prices julia -t 16 source/dairy/gdt-var-forecast.jl` | out-gdt-var-forecast-prices.txt |
| With DLBA W2 on the VAR(1), 12 to 36 months, log prices | `DLBA=yes HORIZONS="24 36 48 60 72" julia -t 16 source/dairy/gdt-var-forecast.jl` | out-gdt-var-forecast-dlba.txt |

Each run takes about 2 minutes without DLBA.

Related files:
- dlba-w2.jl holds the DLBA W2 functions. W2_DRO_fit is the paper's fit_W2_DRO_weighted_AR1_model (source/dairy-price-forecastings.jl) for any number of regressors. temp/dairy/checks/dlba-w2-check.jl shows it gives the paper's coefficients exactly for the VAR(1), and how the radius shrinks the fitted VAR (temp/dairy/checks/dlba-w2-check-prices.jl does the same on prices).
- temp/dairy/checks/scaled-ranges.jl, raw-ranges.jl and price-ranges.jl give the share of observations kept and the explosive fits at each λ, from which the ranges were set.
- temp/dairy/checks/wpf11-var1-t.jl gives the paired t of VAR(1) WPF11 against the best other method from a saved run.
- temp/dairy/checks/logs-vs-prices.jl compares the log-price and price runs on one scale (plain log-price VAR(1) = 100).

## var-monthly-error.jl (earlier VAR(1) runs, 20–21 Dec)

This script fits weighted VAR(1)s with the plain VAR(2) and no change as rivals. Its options:

| Option | Values (default first) | Meaning |
|---|---|---|
| FREQ | monthly, fortnightly | First auction of each month, or every auction from Sept-10 |
| LENGTHS | "1 2 3 4 5 6" | Steps ahead (months or auctions) |
| SCORE | path, end | Mean error over steps 1 to L, or the error at step L only |
| PRICES | logs, dollars | Score and tune on log prices, or on $/t |
| MEAN | path, scenarios, innovations | In $/t: the price of the mean log path, the mean over past error paths weighted by their last pair, or the mean over trajectories driven by the weighted innovations |
| LAST | none | Last auction used, such as May-24 |
| WINDOW | 0 | Steps of past forecasts to tune on (0 = all) |
| ROOT | no, yes | Report root mean squared error ratios |
| WPF22_RANGE | 1,1e5 | Ends of the WPF22 list |
| LOSS | L2, L1 | Squared L1 norm of the error instead (tried and dropped) |

| Output | Command (options before `julia -t 16 source/dairy/var-monthly-error.jl`) |
|---|---|
| out-var-monthly-error.txt | defaults (monthly, log prices, months 1–6, path) |
| out-var-monthly-error-12.txt | `LENGTHS=12` |
| out-var-monthly-error-12-end.txt | `LENGTHS=12 SCORE=end` |
| out-var-monthly-error-12-end-L1.txt | `LENGTHS=12 SCORE=end LOSS=L1` |
| out-var-monthly-error-36.txt | `LENGTHS=36` |
| out-var-monthly-error-1-windows.txt | `LENGTHS=1` with `LAST=May-24` or `LAST=May-26`, each with `WINDOW=0` and `WINDOW=36` |
| out-var-monthly-error-dollars.txt | `PRICES=dollars` with `LENGTHS="1 2 3 4 5 6"`, `LENGTHS=12` and `LENGTHS="24 36"` (also with `SCORE=end`), each with `WINDOW=0` and `WINDOW=36` |
| out-var-fortnightly-dollars.txt | `FREQ=fortnightly PRICES=dollars LENGTHS="1 2 4 6 12 24 48 72"` |
| out-var-long-dollars.txt | the same with `WINDOW=72` |
| out-var-fortnightly-neighbours.txt | `FREQ=fortnightly PRICES=dollars LENGTHS="16 20 24 28 32 36 40 48"`, with and without `SCORE=end` |
| out-var-fortnightly-logs.txt | `FREQ=fortnightly LENGTHS="2 6 12 16 20 24 28 32 36 40 48 72"`, with and without `SCORE=end` |
| out-var-fortnightly-scenario-mean.txt | `FREQ=fortnightly PRICES=dollars MEAN=scenarios LENGTHS="2 6 12 16 20 24 28 32 36 40 48 72"`, with and without `SCORE=end` |
| out-var-fortnightly-innovation-mean.txt | `FREQ=fortnightly PRICES=dollars MEAN=innovations SCORE=end LENGTHS="2 6 12 16 20 24 28 32 36 40 48 72"` |
| out-var-fortnightly-innovation-mean-rmse.txt | the same with `ROOT=yes WPF22_RANGE=1e5,1e7` |
| out-var-fortnightly-floors.txt | `julia -t 16 temp/dairy/checks/floors.jl` and `temp/dairy/checks/floors22.jl`, which read the fortnightly .jls files above (floors on effective pairs, set per method) |

## var-monthly-frozen.jl

Frozen λ_t for the monthly one-month VAR(1) (open window of 12, 24 or 36 months, WPF11 and WPF22): `LAST=May-26 julia -t 16 source/dairy/var-monthly-frozen.jl` and `LAST=May-24 ...`. Outputs are out-var-monthly-frozen-May-26.txt and out-var-monthly-frozen-May-24.txt.

## temp/dairy/checks/ (untracked)

Small diagnostic scripts from these runs, moved from the session scratchpad on 21 Dec. They are run from the repository root and read the .jls files in temp/dairy/.

| Script | What it checks |
|---|---|
| diagnose.jl, correction.jl | The log correction of the mean price and the realised error of the mean path, for equal and WPF11 weights |
| picks.jl | λ picked by tuning over time |
| verify22.jl | WPF22 weights from the interior-point solver against COPT, and its test forecasts at one λ |
| ess-explosive.jl, range22.jl | Effective pairs against explosive fits, by weighting and by WPF22 λ |
| floors.jl, floors22.jl | Per-method floors on effective pairs (cache in ess-cache.jls) |
| scaled-ranges.jl, raw-ranges.jl, price-ranges.jl | Share kept and explosive fits at each λ for scaled costs, raw log-price costs and price costs |
| logs-vs-prices.jl, wpf11-var1-t.jl | Comparisons from the saved gdt-var-forecast runs |
| dlba-w2-check.jl, dlba-w2-check-prices.jl | W2_DRO_fit against the paper's fit, timing, and radius against the fitted VAR |
| paper-check.jl, paper-fine.jl, gdt-weights.jl, time-wpf.jl, time-wpf2.jl | Earlier checks of the paper's dairy WPF, its weights and solver speed (18 Dec) |
| band-check.jl, band-profile.jl, change-reach.jl, own-reach.jl, plain-var-reach.jl, starts-compare.jl, var-check.jl, var-weights-hindsight.jl, hindsight-long.jl, grid-check.jl, wpf-ranges.jl | Earlier checks of the band and path setups and grid reach (20 Dec) |

The .txt files are file lists and notes from the same searches. The other scripts in checks/ (check-price-bands.jl, consistency.jl, profile.jl and others) date from the earlier band work.
