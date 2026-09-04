# Methodology: Tuning Chronos-2 Inference Settings on Electricity Demand

## Objective

The original comparison (`transformers-vs-arima`) called Chronos-2 with one
fixed inference configuration across every dataset and horizon: the maximum
available context (up to 8,192 steps), the trained median quantile as the
point forecast, and `cross_learning=False`. Those were reasonable defaults,
not a tuned choice — nothing in the original run tested whether a different
combination would forecast electricity demand better.

This follow-up asks a narrower question than "does Chronos-2 beat ARIMA": it
already does, badly at 1h and 24h. It asks whether *choosing* Chronos-2's
inference settings, rather than taking the convenient defaults, closes any
more of the remaining gap — specifically at 168h, where Chronos-2's edge over
ARIMA and the naive benchmark nearly disappears (RMSE 2,452.9 vs. 2,859.6 vs.
2,859.1).

Unlike the PatchTST follow-up, this project does not retrain or fine-tune
anything. Chronos-2 ships pretrained, and the pitch of this project is to
find out how much is available *without* touching the weights — a
fundamentally cheaper, faster kind of "tuning" than architecture search.
Fine-tuning (`Chronos2Pipeline.fit`, full or LoRA) is a real, exposed
capability of this model and is a natural next step, but it is out of scope
here by design.

## Scope

- **Dataset:** Electricity-CISO only. No SPY, no airline passengers.
- **Horizons:** All three original horizons — 1h, 24h, 168h. Unlike the
  PatchTST follow-up, there's no horizon to exclude up front: Chronos-2
  already wins comfortably at 1h and 24h, so part of what this search checks
  is whether tuning *also* helps where the model is already strong, or
  whether all the available room is concentrated at 168h.
- **Benchmark to beat:** baseline Chronos-2 (554.8 / 1,558.8 / 2,452.9 RMSE
  at 1h / 24h / 168h), not just ARIMA or Naive.

## Data

Same source, same preprocessing, same frozen structure as the original
experiment:

- Initial training period: January 2019 – December 2024
- Same 84 weekly-spaced forecast origins used in the original walk-forward
  evaluation, starting 2024-12-31 23:00 UTC (last training-only hour before
  the first frozen target, 2025-01-01 00:00 UTC)
- Same regular-hourly-index restoration used by `prepare_electricity`

## What Chronos-2 actually exposes at inference time

Read directly from the installed `chronos-forecasting==2.3.1` package and
the cached `amazon/chronos-2` config (revision `29ec3766…`), not guessed:

| Property | Value |
|---|---|
| Max context length | 8,192 steps |
| Input patch size / stride | 16 / 16 |
| Output patch size | 16 |
| `max_output_patches` (model default) | 64 → single-shot prediction ceiling of 1,024 steps |
| Trained quantile levels | 21 levels, 0.01–0.99 |

The 1,024-step single-shot ceiling is well above all three of our horizons
(1, 24, 168), which means the autoregressive long-horizon unrolling heuristic
in `Chronos2Pipeline.predict` (`_autoregressive_unroll_for_long_horizon`)
**never triggers** under the model's own defaults for this project, even at
168h. That's worth stating plainly before the search, since it rules out one
initially-plausible explanation for the 168h gap (compounding autoregressive
error) — see the `max_output_patches` ablation below for how this is
confirmed rather than assumed.

`Chronos2Pipeline.predict_quantiles` returns a `mean` output that is, by the
package's own comment, literally the 0.5 quantile ("the median is returned
as the mean here") — not a probability-weighted expected value. That
mismatch is the most concrete, best-motivated lever available: this project
reports RMSE as a primary metric (as did both earlier posts), and RMSE is
minimized by the conditional mean, not the median.

## Excluded from the search space, and why

**`cross_learning`.** Enabling it lets the model share information across
every item in a batch. The precondition that makes this well-posed is
genuinely different, concurrent series in the same batch. Our tuning and
evaluation origins are *not* that — they're staggered snapshots of the same
single CISO series, spaced by `step=168` hours, which equals our largest
horizon. That means an origin's own 168h forecast target is exactly the most
recent 168 hours of context available to the *next* origin. Batching
different origins together under `cross_learning=True` would let the model's
shared attention implicitly draw on data that lies inside an earlier origin's
own forecast target — a real leakage risk, not a hypothetical one, given the
`step == max(horizons)` alignment here. Testing `cross_learning` correctly
would require a second, concurrent, genuinely related series at the same
timestamps (e.g., another EIA balancing authority) — not part of the current
frozen data snapshot. Excluded here, flagged as the natural next dataset
expansion.

**Requested `quantile_levels` breadth.** The 21 quantiles are fixed at
pretraining time; asking `predict_quantiles` for more or fewer of them only
changes which of those 21 are returned; it does not change what the model
computes. This isn't an independent lever — it's folded into the
point-forecast extraction method below, which is where the actual choice
lives.

## Search space

| Hyperparameter | Options | Notes |
|---|---|---|
| Context length | 512, 1024, 2048, 4096, 8192 (baseline) | All multiples of the 16-step input patch. Original always used the max available history. |
| Point-forecast extraction | `median` (baseline), `quantile_weighted_mean` | `quantile_weighted_mean` requests all 21 trained quantiles and combines them with the same trapezoidal probability-mass weighting Chronos-2 uses internally for its own long-horizon rollout (`Chronos2Pipeline._get_prob_mass_per_quantile_level`), reimplemented locally rather than calling the private method. Targets the RMSE/median mismatch described above. |
| `max_output_patches` (168h only) | 64 (baseline, already covered above), 4 | Ablation, not expected to win — forces ~3 rounds of autoregressive unrolling instead of Chronos-2's single forward pass, to positively confirm the long-horizon heuristic isn't a source of the 168h gap rather than just assuming it from the 1,024-step ceiling. |

Left fixed: model weights/revision (`amazon/chronos-2` @ `29ec3766…`),
`cross_learning=False`, `batch_size` (throughput only — no effect on results
since `cross_learning=False`), the 21-quantile training grid.

## Search strategy

**Full grid search per horizon, not Optuna/TPE.** Two things make this
different from the PatchTST search: the grid is small (10 configs for 1h and
24h; 11 for 168h once the `max_output_patches` ablation is added), and every
trial is a single zero-shot forward pass — there is no training loop for a
pruner to cut short, and no stochastic seed variance to average out across
runs. A sampler earns its keep when trials are expensive and the space is
large; neither is true here, and a full grid is easier to audit and exactly
reproduce.

Because there's no training cost, this search also doesn't need PatchTST's
compromise of subsampling 8–12 tuning-validation origins — it uses **every**
weekly-spaced origin inside the tuning-validation slice instead (computed at
run time from the committed data, not hard-coded; see
`resolve_tuning_validation_window` in `chronos_search_config.py`), for a less
noisy selection signal.

Tune 1h, 24h, and 168h separately. There's no reason a context length or
point-forecast method that helps at 168h should also be optimal at 1h, and
nothing forces the three horizons to share a winner.

## Preventing tuning leakage

Same nested-split discipline as the PatchTST follow-up, entirely inside the
original training window:

1. **Tuning-validation slice:** 2024-07-01 00:00 UTC through one full step
   (168 hours) before the first frozen origin (2024-12-31 23:00 UTC) — i.e.
   ending 2024-12-24 23:00 UTC. This is computed in code from the committed
   `electricity_ciso_classical_forecasts.csv`'s actual first origin
   timestamp, not a hard-coded date, and the script asserts the resulting
   tuning-validation origins are disjoint from the 84 frozen origins before
   using them.
2. Every tuning-validation origin's own training window is the full
   expanding window before that origin (matching `walk_forward_evaluate`
   exactly), not hard-capped at the slice start.
3. Freeze the winning configuration per horizon once the grid search
   completes.
4. Run the frozen configuration through the full 84-origin walk-forward
   evaluation, exactly as the original Chronos-2 baseline — no further
   adjustment afterward regardless of how it performs.

No frozen evaluation-origin observation is used at any stage of the search.

## Selection criteria

Rank configurations by mean MASE across the tuning-validation origins for
that horizon — comparable across horizons and consistent with the original
experiment's primary comparison metric. Log RMSE and MAE per trial as well.

## Final evaluation

Freeze the winning configuration per horizon, then run it through the same
walk-forward process as the original Chronos-2 baseline: all 84 frozen
origins, same expanding window, same frozen-origin assertion
(`_assert_frozen_origins`), same audit checks
(`audit_chronos_results`-equivalent), same MASE seasonality (168).

## Reporting

- RMSE, MAE, MASE at 1h, 24h, 168h for tuned Chronos-2 vs. baseline
  Chronos-2, ARIMA, and Naive.
- Diebold-Mariano tests (tuned vs. baseline Chronos-2, tuned vs. ARIMA),
  Holm-adjusted, matching the original methodology.
- Compute cost: total forward passes for the grid search (≈10–11 configs ×
  however many tuning-validation origins land in the slice, per horizon)
  plus the final walk-forward runs, contrasted with Chronos-2's baseline
  near-zero inference cost and PatchTST's ~53-minute retrain. The likely
  finding is that the entire search costs a small multiple of a single
  baseline run — in sharp contrast to PatchTST's architecture search — and
  that contrast is itself worth stating plainly in the writeup.

## What would make this a positive result

- **Strong positive:** tuned Chronos-2 beats or statistically ties the
  baseline at 168h — where the original edge over ARIMA/Naive nearly
  vanished — without giving up ground at 1h or 24h.
- **Moderate positive:** no horizon improves significantly, but the grid
  search rules out context length, point-forecast extraction, and the
  long-horizon heuristic as sources of the 168h gap, narrowing what's left:
  most likely genuine forecast uncertainty at that horizon, or something
  only fine-tuning could reach.
- **Null result:** every configuration in the grid lands within noise of the
  baseline. Still worth publishing — it would mean Chronos-2's convenience
  defaults (max context, median point forecast) already sit at or near a
  local optimum for this task, extending the original post's "pretraining
  dominates" thesis one step further: not just architecture search, but
  inference-time tuning too, has limited room to add value once a
  foundation model is already well-pretrained for the domain.
