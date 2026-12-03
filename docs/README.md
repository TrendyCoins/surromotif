# docs — progress, rules, results

- `progress.md` — what was done in each session, checks with numbers, what is next.
- `rules.md` — rules and thresholds of the checks, each written before its run and never changed afterwards.
- `pine_limits.md` — TradingView limits, script sizes and measurements.
- `mri_improvements.md` — improvements of the MRI models found but not yet adopted: in the indicator's model, in the
  website model F1 (deferred until its next retraining) and in the volatility head; what each gave, what it would cost,
  where it is recorded.
- `checks/pb5/` — results of the checks of the current indicator; `checks/f1h/` — of F1 on 1H (package `f1h/`);
  `checks/f1h_tf/` — of the wrapper of the line M on 15M / 30M (stand, regression with the research file);
  `checks/legacy/` — of the earlier models and of session 4.
