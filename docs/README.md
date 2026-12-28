# docs — progress, rules, results

- `progress.md` — what was done in each session, checks with numbers, what is next.
- `rules.md` — rules and thresholds of the checks, each written before its run and never changed afterwards.
- `pine_limits.md` — TradingView limits, script sizes and measurements.
- `mri_improvements.md` — the MRI model: what was tested in the set-up, architecture and inputs (what helps, what is
  noise, what hurts) and improvements found but not yet adopted — in the indicator's model, in the website model F1
  (deferred until its next retraining) and in the volatility head; where each is recorded.
- `fairway_bands.md` — Fairway Bands, the second indicator (in development): what it shows, the corridor model, its
  variants and their cost in Pine, how the model was chosen (rules written before the runs), the final weights
  (the chosen model retrained on all data, for 5M and for the website's 15M, 30M and 1H models), the multiplier of the
  hour-of-week table for BTC and ETH, the code and how to run it, and what comes next.
- `checks/pb5/` — results of the checks of the current indicator; `checks/f1h/` — of F1 on 1H (package `f1h/`);
  `checks/f1h_tf/` — of the wrapper of the line M on 15M / 30M (stand, regression with the research file);
  `checks/legacy/` — of the earlier models and of session 4.
