"""
Final 84-origin walk-forward evaluation for the frozen tuned Chronos-2
inference-time configs (1h, 24h, 168h) selected by the grid searches in
chronos_search_config.py.

Reuses the original repo's walk_forward_evaluate / data loading /
Chronos-2 pipeline loader / audit_chronos_results / Diebold-Mariano test
unmodified (read-only import; nothing is written back to that repo).
Origins are guaranteed identical to the 84 frozen evaluation origins used by
the original baseline Chronos-2 run:

- The original run bounded its origins with max_horizon=168 (its horizons
  list was [1, 24, 168]).
- walk_forward_evaluate() derives its origin set from
  last_origin = nobs - max_horizon, so calling it with horizons=[24] alone
  would let origins extend 144 hours further than the frozen set.
- To prevent that, the input series is tail-trimmed by (168 - horizon)
  hours before calling walk_forward_evaluate, so its own origin-generation
  formula reproduces the exact same absolute origin positions as the
  original run, for every horizon.

An explicit assertion further confirms the resulting origins match the 84
origins recorded in the original repo's frozen Chronos-2 forecast file
before any inference happens.

Each horizon uses its own separately-tuned inference config (context
length, point-forecast extraction, and -- at 168h only -- max_output_patches),
per the tuning methodology's requirement to tune horizons separately.

Outputs (forecasts / metrics / a tuned-vs-baseline comparison with
Diebold-Mariano tests) are written to this repo's results/ directory only.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_REPO = PROJECT_ROOT.parent / "transformers-vs-arima"

if not ORIGINAL_REPO.exists():
    raise FileNotFoundError(
        f"Original repo not found at {ORIGINAL_REPO}. This script reuses "
        "its walk-forward evaluation, Chronos-2 pipeline loader, audit "
        "checks, and Diebold-Mariano test rather than reimplementing them."
    )

if str(ORIGINAL_REPO) not in sys.path:
    sys.path.insert(0, str(ORIGINAL_REPO))

from src.data import load_electricity  # noqa: E402
from src.evaluation import (  # noqa: E402
    generate_forecast_origins,
    summarize_results,
    walk_forward_evaluate,
)
from src.preprocessing import prepare_electricity  # noqa: E402
from src.models_transformer import load_chronos_2_pipeline  # noqa: E402
from src.final_analysis import (  # noqa: E402
    _holm_adjust,
    diebold_mariano_test,
)
from run_chronos_classical_comparison import audit_chronos_results  # noqa: E402

# chronos_search_config.py lives next to this script; python adds this
# script's own directory to sys.path[0] automatically.
from chronos_search_config import TunableChronos2ForecastAdapter  # noqa: E402

FORECAST_DIR = PROJECT_ROOT / "results" / "forecasts"
METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
SEARCH_DIR = PROJECT_ROOT / "results" / "search"
FORECAST_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

FROZEN_CHRONOS_FORECASTS = (
    ORIGINAL_REPO / "results" / "forecasts" / "electricity_ciso_chronos_forecasts.csv"
)
FROZEN_CLASSICAL_FORECASTS = (
    ORIGINAL_REPO / "results" / "forecasts" / "electricity_ciso_classical_forecasts.csv"
)

ORIGINAL_MAX_HORIZON = 168  # bounds the frozen 84 origins in the original run
TEST_START = pd.Timestamp("2025-01-01", tz="UTC")
STEP = 168
MASE_SEASONALITY = 168
EXPECTED_ORIGINS = 84
BATCH_SIZE = 8
ARIMA_MODEL_NAME = "Log weekly-difference ARIMA(2,0,2)"


def load_frozen_config(horizon):
    """
    Reconstruct the winning trial's config directly from the grid search's
    saved trial history (not hand-transcribed), ranked by tuning-slice MASE
    -- the selection criterion in chronos_tuning_methodology.md.
    """

    trials = pd.read_csv(SEARCH_DIR / f"chronos_search_h{horizon}_trials.csv")
    if trials.empty:
        raise ValueError(f"No search trials found for horizon={horizon}.")

    best = trials.loc[trials["mase"].idxmin()]

    raw_max_output_patches = best["max_output_patches"]
    max_output_patches = (
        None if pd.isna(raw_max_output_patches) else int(raw_max_output_patches)
    )

    config = {
        "context_length": int(best["context_length"]),
        "point_forecast_method": str(best["point_forecast_method"]),
        "max_output_patches": max_output_patches,
    }
    return config, float(best["mase"]), int(best["trial_id"])


def assert_matches_frozen_origins(origin_dates, frozen_path):
    frozen = (
        pd.to_datetime(
            pd.read_csv(frozen_path, usecols=["origin"], parse_dates=["origin"])[
                "origin"
            ],
            utc=True,
        )
        .drop_duplicates()
        .sort_values()
        .tolist()
    )
    observed = sorted(pd.Timestamp(d) for d in origin_dates)
    if observed != frozen:
        raise AssertionError(
            "Tuned Chronos-2 evaluation origins do not exactly match the 84 "
            "frozen origins from the original baseline run. Stopping rather "
            "than scoring against a different evaluation set."
        )


def evaluate_frozen_config(horizon, pipeline, device):
    data = prepare_electricity(load_electricity(balancing_authority="CISO"))

    trim = ORIGINAL_MAX_HORIZON - horizon
    data_view = data.iloc[: len(data) - trim] if trim > 0 else data

    initial_train_size = data_view.index.searchsorted(TEST_START)

    origins = generate_forecast_origins(
        data=data_view,
        initial_train_size=initial_train_size,
        max_horizon=horizon,
        step=STEP,
    )
    origin_dates = [data_view.index[o - 1] for o in origins]
    assert_matches_frozen_origins(origin_dates, FROZEN_CHRONOS_FORECASTS)

    if len(origins) != EXPECTED_ORIGINS:
        raise AssertionError(
            f"Expected {EXPECTED_ORIGINS} origins for horizon={horizon}; "
            f"got {len(origins)}."
        )

    config, search_mase, trial_number = load_frozen_config(horizon)
    print(f"=== Final evaluation: horizon={horizon} ===")
    print(f"Frozen from search trial #{trial_number}, tuning-slice MASE={search_mase:.4f}")
    print(f"Config: {config}")
    print(f"Origins: {len(origins)}")

    adapter = TunableChronos2ForecastAdapter(pipeline=pipeline, device=device, **config)
    adapter.prepare_origins(
        series=data_view["y"], origins=origins, horizon=horizon, batch_size=BATCH_SIZE
    )

    results = walk_forward_evaluate(
        data=data_view,
        target_col="y",
        model_func=adapter,
        model_name="Chronos-2-Tuned",
        dataset_name="Electricity-CISO",
        horizons=[horizon],
        initial_train_size=initial_train_size,
        step=STEP,
        window="expanding",
        mase_seasonality=MASE_SEASONALITY,
    )

    if results["origin"].nunique() != EXPECTED_ORIGINS:
        raise AssertionError("Unexpected number of evaluated origins.")

    assert_matches_frozen_origins(
        results["origin"].drop_duplicates(), FROZEN_CHRONOS_FORECASTS
    )

    audit_chronos_results(
        results=results,
        data=data_view,
        mase_seasonality=MASE_SEASONALITY,
        expected_origins=EXPECTED_ORIGINS,
        max_context_length=adapter.context_length,
    )

    summary = summarize_results(results=results, include_direction=True)
    timing = (
        results.groupby(["dataset", "model", "horizon"], as_index=False)[
            "inference_elapsed_seconds"
        ]
        .mean()
        .rename(columns={"inference_elapsed_seconds": "mean_inference_time"})
    )
    summary = summary.drop(columns=["mean_elapsed_seconds"]).merge(
        timing, on=["dataset", "model", "horizon"], how="left", validate="one_to_one"
    )
    summary["mean_elapsed_seconds"] = summary["mean_inference_time"]
    summary["search_trial_number"] = trial_number
    summary["search_tuning_slice_mase"] = search_mase
    for key, value in config.items():
        summary[f"frozen_{key}"] = value

    results.to_csv(
        FORECAST_DIR / f"electricity_ciso_chronos_tuned_h{horizon}_forecasts.csv",
        index=False,
    )
    summary.to_csv(
        METRICS_DIR / f"electricity_ciso_chronos_tuned_h{horizon}_metrics.csv",
        index=False,
    )

    print(summary.to_string(index=False))
    print()

    return summary, results


def build_comparison(tuned_results_by_horizon):
    """
    RMSE / MAE / MASE for tuned Chronos-2 vs. baseline Chronos-2, ARIMA, and
    Naive at each horizon, plus Holm-adjusted Diebold-Mariano tests
    (tuned vs. baseline Chronos-2, tuned vs. ARIMA).
    """

    baseline_chronos = pd.read_csv(
        FROZEN_CHRONOS_FORECASTS, parse_dates=["origin"]
    )
    classical = pd.read_csv(FROZEN_CLASSICAL_FORECASTS, parse_dates=["origin"])

    metric_rows = []
    dm_rows = []

    for horizon, tuned_results in tuned_results_by_horizon.items():
        tuned = tuned_results[["origin", "actual", "forecast"]].copy()
        tuned["model"] = "Chronos-2-Tuned"

        baseline = baseline_chronos[baseline_chronos["horizon"] == horizon][
            ["origin", "actual", "forecast"]
        ].copy()
        baseline["model"] = "Chronos-2"

        arima = classical[
            (classical["horizon"] == horizon)
            & (classical["model"] == ARIMA_MODEL_NAME)
        ][["origin", "actual", "forecast"]].copy()
        arima["model"] = ARIMA_MODEL_NAME

        naive = classical[
            (classical["horizon"] == horizon) & (classical["model"] == "Naive")
        ][["origin", "actual", "forecast"]].copy()
        naive["model"] = "Naive"

        for name, frame in [
            ("Chronos-2-Tuned", tuned),
            ("Chronos-2", baseline),
            (ARIMA_MODEL_NAME, arima),
            ("Naive", naive),
        ]:
            actual = frame["actual"].to_numpy()
            forecast = frame["forecast"].to_numpy()
            metric_rows.append(
                {
                    "horizon": horizon,
                    "model": name,
                    "n_forecasts": len(frame),
                    "rmse": np.sqrt(np.mean((actual - forecast) ** 2)),
                    "mae": np.mean(np.abs(actual - forecast)),
                }
            )

        for model_a, frame_a, model_b, frame_b, label in [
            (
                "Chronos-2-Tuned",
                tuned,
                "Chronos-2",
                baseline,
                "Tuned vs. baseline Chronos-2",
            ),
            (
                "Chronos-2-Tuned",
                tuned,
                ARIMA_MODEL_NAME,
                arima,
                "Tuned Chronos-2 vs. ARIMA",
            ),
        ]:
            paired = frame_a.merge(
                frame_b, on="origin", suffixes=("_a", "_b"), validate="one_to_one"
            )
            if not np.allclose(paired["actual_a"], paired["actual_b"]):
                raise AssertionError(f"Unpaired actuals for horizon={horizon}, {label}.")

            errors_a = paired["actual_a"].to_numpy() - paired["forecast_a"].to_numpy()
            errors_b = paired["actual_b"].to_numpy() - paired["forecast_b"].to_numpy()

            dm_result = diebold_mariano_test(
                errors_a=errors_a, errors_b=errors_b, horizon=horizon, origin_step=STEP
            )
            dm_rows.append(
                {
                    "horizon": horizon,
                    "comparison": label,
                    "model_a": model_a,
                    "model_b": model_b,
                    **dm_result,
                }
            )

    metrics = pd.DataFrame(metric_rows).sort_values(["horizon", "rmse"])
    dm_tests = pd.DataFrame(dm_rows)
    dm_tests["p_value_holm"] = _holm_adjust(dm_tests["p_value"].to_numpy())

    return metrics, dm_tests


def main():
    pipeline, device = load_chronos_2_pipeline(device=None)

    tuned_summaries = []
    tuned_results_by_horizon = {}
    for horizon in (1, 24, 168):
        summary, results = evaluate_frozen_config(horizon, pipeline, device)
        tuned_summaries.append(summary)
        tuned_results_by_horizon[horizon] = results

    combined_summary = pd.concat(tuned_summaries, ignore_index=True)
    combined_summary.to_csv(
        METRICS_DIR / "electricity_ciso_chronos_tuned_comparison.csv", index=False
    )

    metrics, dm_tests = build_comparison(tuned_results_by_horizon)
    metrics.to_csv(METRICS_DIR / "electricity_ciso_chronos_tuned_vs_baselines.csv", index=False)
    dm_tests.to_csv(METRICS_DIR / "electricity_ciso_chronos_tuned_dm_tests.csv", index=False)

    print("=== Tuned vs. baseline RMSE/MAE ===")
    print(metrics.to_string(index=False))
    print()
    print("=== Diebold-Mariano tests (Holm-adjusted) ===")
    print(
        dm_tests[
            [
                "horizon",
                "comparison",
                "mean_squared_error_a",
                "mean_squared_error_b",
                "test_statistic",
                "p_value",
                "p_value_holm",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
