# chronos-hyperparameters

Follow-up to [`transformers-vs-arima`](../transformers-vs-arima), asking
whether Chronos-2's *inference-time* settings can be tuned to improve on its
zero-shot electricity-demand forecasts, without fine-tuning the model.

Start with
[`methodology/chronos_tuning_methodology.md`](methodology/chronos_tuning_methodology.md)
for scope, the search space, and the leakage-prevention design.
`methodology/chronos_search_config.py` runs the per-horizon grid search
against a tuning-validation slice inside the original training window; it
reuses `transformers-vs-arima`'s data loading, preprocessing, and
walk-forward evaluator directly (read-only), so that repo must sit alongside
this one on disk.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe methodology\chronos_search_config.py
```

Edit `HORIZON` at the top of `chronos_search_config.py` to run the search for
1h, 24h, or 168h (168h also runs the `max_output_patches` ablation). Trial
results are written to `results/search/`.

