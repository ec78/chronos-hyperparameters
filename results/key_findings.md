# Chronos-2 inference-time tuning: key findings

Electricity-CISO only, 84 frozen walk-forward origins, horizons 1h/24h/168h.
Full methodology: [`methodology/chronos_tuning_methodology.md`](../methodology/chronos_tuning_methodology.md).
Reproduces from [`methodology/chronos_search_config.py`](../methodology/chronos_search_config.py)
(grid search) and [`methodology/run_final_evaluation.py`](../methodology/run_final_evaluation.py)
(frozen 84-origin evaluation).

## Headline result

**Null result.** None of the three frozen, tuned configurations beat baseline
Chronos-2 by a statistically significant margin (Holm-adjusted Diebold-Mariano,
tuned vs. baseline: p = 0.56, 0.55, 0.55 at 1h/24h/168h). Two horizons moved
in the hoped-for direction by a small amount; the third moved backward. Both
outcomes are informative: Chronos-2's convenience defaults (max context,
median point forecast) are already close to a local optimum on this task, and
the 168h result is a clean demonstration of why the project's leakage-safe
tuning-validation split matters, not just a formality.

## Final evaluation: tuned vs. baseline Chronos-2, ARIMA, Naive

All 84 frozen origins, RMSE:

| Horizon | Chronos-2-Tuned | Chronos-2 (baseline) | Δ RMSE | ARIMA | Naive |
|---|---:|---:|---:|---:|---:|
| 1h | 543.2 | 554.8 | **−2.1%** | 940.8 | 1036.5 |
| 24h | 1531.8 | 1558.8 | **−1.7%** | 3102.5 | 1579.5 |
| 168h | 2522.9 | 2452.9 | **+2.9%** | 2859.6 | 2859.1 |

MASE tells the same story:

| Horizon | Chronos-2-Tuned | Chronos-2 (baseline) | Δ MASE |
|---|---:|---:|---:|
| 1h | 0.2424 | 0.2453 | −1.2% |
| 24h | 0.6662 | 0.6780 | −1.7% |
| 168h | 1.0912 | 1.0456 | **+4.4%** |

Tuned Chronos-2 still comfortably beats ARIMA and Naive at every horizon —
tuning changed nothing about that part of the original post's conclusion.

## Frozen configurations

Selected by mean MASE on the 26-origin tuning-validation slice (2024-07-01
through 2024-12-22, entirely inside the original training window, disjoint
from the 84 frozen origins):

| Horizon | Context length | Point-forecast method | max_output_patches | Tuning-slice MASE |
|---|---:|---|---:|---:|
| 1h | 1024 | quantile_weighted_mean | default (64) | 0.2225 |
| 24h | 2048 | quantile_weighted_mean | default (64) | 0.8124 |
| 168h | 8192 | median | **4** (forces autoregressive unrolling) | 1.7634 |

Baseline (original run) always used context=8192, point-forecast=median,
default max_output_patches — the same on the tuning slice as it is
everywhere else.

## The 168h reversal

This is the most useful finding in the project, not the disappointing one.

The winning 168h config (`max_output_patches=4`) forces Chronos-2 into ~3
rounds of its autoregressive long-horizon unrolling heuristic instead of the
single forward pass it uses by default (168h is well inside the model's
1,024-step single-shot ceiling, so unrolling never triggers unless forced).
The methodology doc predicted this would *not* help — unrolling adds
compounding error, it doesn't remove it. On the 26-origin tuning slice it
nonetheless won convincingly (MASE 1.763 vs. the untouched baseline's 1.899
on that same slice), edging out two ordinary short-context configs
(context=1024 median: 1.7845; context=1024 quantile-weighted-mean: 1.8059)
by a margin that looked real.

It did not generalize. On the full 84-origin frozen evaluation, the same
frozen config produced worse RMSE and MASE than doing nothing at all
(2522.9 vs. 2452.9 RMSE; 1.0912 vs. 1.0456 MASE) — the opposite of what the
tuning slice predicted. Per the project's own rule, this config was frozen
*before* being run against the 84 origins and was not swapped out afterward:
that discipline is exactly what surfaces this kind of overfit selection
instead of silently reporting on it.

Two things point at *why* it didn't generalize, rather than treating it as
unexplained noise: 26 origins is a small sample for detecting a horizon-168
effect where per-origin error is already large and highly variable, and the
two short-context runners-up on the same slice — which reflect the
"shorter context helps" pattern that *did* hold up at 1h/24h — lost to the
unrolling config by a margin well within what 26 origins can distinguish
from chance.

## Statistical comparisons

Diebold-Mariano, squared-loss, Bartlett HAC, Holm-adjusted across all 6 tests:

| Horizon | Comparison | Test statistic | p (Holm) |
|---|---|---:|---:|
| 1h | Tuned vs. baseline Chronos-2 | −0.58 | 0.563 |
| 1h | Tuned Chronos-2 vs. ARIMA | −3.68 | **0.002** |
| 24h | Tuned vs. baseline Chronos-2 | −1.10 | 0.553 |
| 24h | Tuned Chronos-2 vs. ARIMA | −3.66 | **0.002** |
| 168h | Tuned vs. baseline Chronos-2 | +1.34 | 0.553 |
| 168h | Tuned Chronos-2 vs. ARIMA | −2.05 | 0.176 |

Tuned Chronos-2's edge over ARIMA remains significant at 1h/24h (unchanged
from baseline) and remains non-significant at 168h (also unchanged from
baseline) — tuning didn't move Chronos-2's standing relative to ARIMA in
either direction.

## Computational cost

Grid search: 27 trials total (10 at 1h, 10 at 24h, 11 at 168h) × 26
tuning-validation origins, all zero-shot forward passes, no training loop —
finished in about 6 minutes on CPU. Final 84-origin evaluation for all three
frozen configs: a few more minutes, dominated by the 168h/context-8192 case
(≈12s/origin due to the forced unrolling). Total project compute is a small
multiple of a single baseline run — in sharp contrast to the PatchTST
follow-up's architecture search, which required retraining from scratch at
every trial and every one of the 84 final origins. That contrast is itself a
finding: even a null result costs almost nothing to obtain when the model
being tuned needs no retraining.

## Reproducibility and limitations

- All forecasts, metrics, and DM test inputs were generated by
  `run_final_evaluation.py` and audited against the frozen baseline's origin
  set and per-row invariants (`audit_chronos_results`, reused unmodified
  from `transformers-vs-arima`) before being saved.
- `cross_learning` was excluded from the search entirely (see the
  methodology doc) — this project says nothing about whether batching
  Chronos-2 with genuinely concurrent, related series would help.
- Fine-tuning (`Chronos2Pipeline.fit`, full or LoRA) was out of scope by
  design. The null result here is about inference-time settings only; it
  does not imply fine-tuning would also fail to move these numbers.
- Single dataset (Electricity-CISO). Nothing here generalizes to SPY or
  Airline without rerunning the same search there.
- The 168h grid search used only 26 tuning-validation origins because that's
  what fits disjointly inside the original training window without touching
  the frozen 84 — the reversal finding above is itself evidence that this
  is likely too few origins to reliably select a 168h configuration, not
  just a one-off surprise.
