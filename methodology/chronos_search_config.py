"""
Hyperparameter search skeleton for Chronos-2 inference-time settings on
electricity demand.

Scope: Electricity-CISO only, all three original horizons (1h, 24h, 168h),
tuned separately. No fine-tuning -- every trial is a zero-shot forward pass
through the frozen `amazon/chronos-2` weights with different context length,
point-forecast extraction, and (168h only) max_output_patches settings.
`cross_learning` is intentionally not part of the search space; see
chronos_tuning_methodology.md for why.

This script reuses the original comparison repo's data loading,
preprocessing, walk-forward evaluator, and Chronos-2 pipeline loader by
importing them directly from that repo (read-only -- nothing here writes to
or installs into that repo). All outputs of this script (venv, search
results) live in this repo instead.

The tuning-validation slice is 2024-07-01 00:00 UTC through one full step
(168 hours) before the first frozen walk-forward origin. The end boundary is
computed here from the committed classical forecasts, not hard-coded, and
the resulting tuning-validation origins are asserted disjoint from the 84
frozen origins before any trial runs.
"""

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reuse the original repo's code (read-only import, sibling directory)
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ORIGINAL_REPO = PROJECT_ROOT.parent / "transformers-vs-arima"

if not ORIGINAL_REPO.exists():
    raise FileNotFoundError(
        f"Original repo not found at {ORIGINAL_REPO}. This script reuses its "
        "data loading, preprocessing, walk-forward evaluator, and Chronos-2 "
        "pipeline loader rather than reimplementing them -- it must sit next "
        "to chronos-hyperparameters as 'transformers-vs-arima'."
    )

if str(ORIGINAL_REPO) not in sys.path:
    sys.path.insert(0, str(ORIGINAL_REPO))

from src.data import load_electricity  # noqa: E402
from src.preprocessing import prepare_electricity  # noqa: E402
from src.evaluation import (  # noqa: E402
    generate_forecast_origins,
    mae,
    rmse,
    walk_forward_evaluate,
)
from src.models_transformer import (  # noqa: E402
    CHRONOS_2_MODEL_ID,
    CHRONOS_2_REVISION,
    load_chronos_2_pipeline,
)

FROZEN_CLASSICAL_FORECASTS = (
    ORIGINAL_REPO / "results" / "forecasts" / "electricity_ciso_classical_forecasts.csv"
)

RESULTS_DIR = PROJECT_ROOT / "results" / "search"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

HORIZON = 24  # run this whole script three times: once each for 1, 24, 168
MASE_SEASONALITY = 168
STEP = 168  # matches the original electricity walk-forward step
TUNING_START = pd.Timestamp("2024-07-01", tz="UTC")
BATCH_SIZE = 8

CONTEXT_LENGTH_GRID = [512, 1024, 2048, 4096, 8192]
POINT_FORECAST_METHODS = ["median", "quantile_weighted_mean"]

# Only evaluated at 168h. 64 (the model's own default) is already covered by
# the baseline grid config (context_length=8192, point_forecast_method=
# "median"); 4 forces ~3 rounds of autoregressive unrolling instead of
# Chronos-2's normal single forward pass, as a check that the long-horizon
# heuristic isn't quietly hurting 168h forecasts.
MAX_OUTPUT_PATCHES_ABLATION_168H = [4]

TRAINED_QUANTILES = [
    0.01, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5,
    0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.99,
]


def _trapezoidal_quantile_weights(quantile_levels):
    """
    Reimplementation of Chronos-2's own internal quantile weighting
    (Chronos2Pipeline._get_prob_mass_per_quantile_level), used to turn the
    full predicted quantile grid into an RMSE-oriented point estimate
    instead of the package's median-as-mean shortcut.
    """

    levels = np.asarray(quantile_levels, dtype=float)
    boundaries = np.concatenate([[0.0], levels, [1.0]])
    mass = (boundaries[2:] - boundaries[:-2]) / 2
    return mass / mass.sum()


class TunableChronos2ForecastAdapter:
    """
    Chronos-2 adapter with context length, point-forecast extraction, and
    max_output_patches exposed as configuration -- everything the frozen
    `Chronos2ForecastAdapter` in transformers-vs-arima hard-codes to a
    single choice. cross_learning is intentionally not exposed; see the
    methodology doc.
    """

    def __init__(
        self,
        pipeline,
        device,
        context_length,
        point_forecast_method="median",
        max_output_patches=None,
        model_id=CHRONOS_2_MODEL_ID,
        model_revision=CHRONOS_2_REVISION,
    ):
        if point_forecast_method not in ("median", "quantile_weighted_mean"):
            raise ValueError(
                f"Unknown point_forecast_method: {point_forecast_method!r}"
            )

        self.pipeline = pipeline
        self.device = device
        self.context_length = int(context_length)
        self.point_forecast_method = point_forecast_method
        self.max_output_patches = max_output_patches
        self.model_id = model_id
        self.model_revision = model_revision
        self._forecast_cache = {}

    def _extract_point_forecast(self, quantiles, mean):
        if self.point_forecast_method == "median":
            # predict_quantiles' "mean" output is documented to equal the
            # 0.5 quantile -- this is the original adapter's behavior.
            return mean

        weights = _trapezoidal_quantile_weights(TRAINED_QUANTILES)
        # quantiles: (horizon, len(TRAINED_QUANTILES))
        return quantiles @ weights

    def prepare_origins(self, series, origins, horizon, batch_size=BATCH_SIZE):
        """Forecast all origins using only each origin's history."""

        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        self._forecast_cache = {}
        quantile_levels = (
            [0.5]
            if self.point_forecast_method == "median"
            else TRAINED_QUANTILES
        )

        predict_kwargs = {"cross_learning": False}
        if self.max_output_patches is not None:
            predict_kwargs["max_output_patches"] = self.max_output_patches

        batch = []
        for origin in origins:
            train = series.iloc[:origin]
            context = np.asarray(
                train.iloc[-self.context_length:], dtype=np.float32
            )
            batch.append(
                {
                    "train_size": len(train),
                    "context": context,
                    "context_end": train.index[-1],
                }
            )

            if len(batch) == batch_size:
                self._predict_batch(batch, horizon, quantile_levels, predict_kwargs)
                batch = []

        if batch:
            self._predict_batch(batch, horizon, quantile_levels, predict_kwargs)

    def _predict_batch(self, batch, horizon, quantile_levels, predict_kwargs):
        # Diagnostic schema mirrors the frozen `Chronos2ForecastAdapter` in
        # transformers-vs-arima/src/models_transformer.py so that repo's
        # `audit_chronos_results` can be reused unmodified against a frozen
        # tuned config in run_final_evaluation.py.
        inputs = [item["context"] for item in batch]

        start_time = time.perf_counter()

        try:
            with warnings.catch_warnings(record=True) as caught_warnings:
                warnings.simplefilter("always")

                quantiles_list, means_list = self.pipeline.predict_quantiles(
                    inputs=inputs,
                    prediction_length=horizon,
                    quantile_levels=quantile_levels,
                    batch_size=len(inputs),
                    context_length=self.context_length,
                    **predict_kwargs,
                )
        except Exception as error:
            origin_sizes = [item["train_size"] for item in batch]
            raise RuntimeError(
                "Chronos-2 inference failed for training sizes "
                f"{origin_sizes}: {error}"
            ) from error

        elapsed_seconds = time.perf_counter() - start_time

        for caught in caught_warnings:
            warnings.warn_explicit(
                message=caught.message,
                category=caught.category,
                filename=caught.filename,
                lineno=caught.lineno,
            )

        warning_text = " | ".join(str(caught.message) for caught in caught_warnings)

        if len(quantiles_list) != len(batch):
            raise ValueError(
                "Chronos-2 returned an unexpected number of point forecasts."
            )

        seconds_per_origin = elapsed_seconds / len(batch)

        for item, quantiles, mean in zip(batch, quantiles_list, means_list):
            # Both arrive as (n_variates=1, horizon, ...) CPU tensors.
            quantiles = quantiles.squeeze(0).detach().cpu().numpy()
            mean = mean.squeeze(0).detach().cpu().numpy()

            forecast = self._extract_point_forecast(quantiles, mean)

            if len(forecast) != horizon:
                raise ValueError("Chronos-2 returned an unexpected forecast length.")

            self._forecast_cache[item["train_size"]] = {
                "forecast": forecast,
                "model_identifier": self.model_id,
                "model_revision": self.model_revision,
                "device": self.device,
                "history_length": item["train_size"],
                "context_length": len(item["context"]),
                "max_context_length": self.context_length,
                "context_truncated": item["train_size"] > self.context_length,
                "context_end": item["context_end"],
                "point_forecast_method": self.point_forecast_method,
                "max_output_patches_override": (
                    self.max_output_patches
                    if self.max_output_patches is not None
                    else ""
                ),
                "inference_elapsed_seconds": seconds_per_origin,
                "inference_batch_size": len(batch),
                "forecast_is_finite": bool(np.all(np.isfinite(forecast))),
                "inference_warning": warning_text,
                "inference_exception": "",
            }

    def __call__(self, train, horizon=1):
        train_size = len(train)

        if train_size not in self._forecast_cache:
            raise KeyError(
                "Chronos-2 forecast was not prepared for training size "
                f"{train_size}."
            )

        return self._forecast_cache[train_size].copy()


# ---------------------------------------------------------------------------
# Tuning-validation window (leakage-safe, computed from committed data)
# ---------------------------------------------------------------------------

def resolve_tuning_validation_window(data, horizon):
    """
    Compute a tuning-validation origin range that sits entirely inside the
    original training period and is provably disjoint from the 84 frozen
    walk-forward origins, by reading the first frozen origin directly from
    the committed classical forecasts rather than hard-coding a boundary.
    """

    classical = pd.read_csv(FROZEN_CLASSICAL_FORECASTS, parse_dates=["origin"])
    first_frozen_origin = classical["origin"].min()

    tuning_end = first_frozen_origin - pd.Timedelta(hours=STEP)

    initial_train_size = data.index.searchsorted(TUNING_START)
    tuning_end_position = data.index.get_loc(tuning_end) + 1

    truncated_data = data.iloc[: tuning_end_position + horizon]

    tuning_origins = generate_forecast_origins(
        data=truncated_data,
        initial_train_size=initial_train_size,
        max_horizon=horizon,
        step=STEP,
    )

    frozen_origin_positions = {
        data.index.get_loc(ts) + 1
        for ts in classical["origin"].drop_duplicates()
    }

    if frozen_origin_positions & set(tuning_origins):
        raise AssertionError(
            "Tuning-validation origins overlap the frozen evaluation origins."
        )

    return truncated_data, initial_train_size, tuning_origins


# ---------------------------------------------------------------------------
# Grid search
# ---------------------------------------------------------------------------

def build_grid(horizon):
    configs = [
        {
            "context_length": context_length,
            "point_forecast_method": method,
            "max_output_patches": None,
        }
        for context_length in CONTEXT_LENGTH_GRID
        for method in POINT_FORECAST_METHODS
    ]

    if horizon == 168:
        configs += [
            {
                "context_length": 8192,
                "point_forecast_method": "median",
                "max_output_patches": max_output_patches,
            }
            for max_output_patches in MAX_OUTPUT_PATCHES_ABLATION_168H
        ]

    return configs


def run_grid_search(horizon, pipeline=None, device=None):
    data = prepare_electricity(load_electricity(balancing_authority="CISO"))

    truncated_data, initial_train_size, tuning_origins = (
        resolve_tuning_validation_window(data, horizon)
    )

    print(f"Horizon {horizon}h: {len(tuning_origins)} tuning-validation origins")

    if pipeline is None:
        pipeline, device = load_chronos_2_pipeline(device=None)

    configs = build_grid(horizon)

    trial_rows = []

    for trial_id, config in enumerate(configs):
        adapter = TunableChronos2ForecastAdapter(
            pipeline=pipeline, device=device, **config
        )

        adapter.prepare_origins(
            series=truncated_data["y"],
            origins=tuning_origins,
            horizon=horizon,
            batch_size=BATCH_SIZE,
        )

        results = walk_forward_evaluate(
            data=truncated_data,
            target_col="y",
            model_func=adapter,
            model_name=f"Chronos-2-trial-{trial_id}",
            dataset_name="Electricity-CISO-tuning",
            horizons=[horizon],
            initial_train_size=initial_train_size,
            step=STEP,
            window="expanding",
            mase_seasonality=MASE_SEASONALITY,
        )

        row = {
            "trial_id": trial_id,
            "horizon": horizon,
            **config,
            "rmse": rmse(results["actual"], results["forecast"]),
            "mae": mae(results["actual"], results["forecast"]),
            "mase": results["scaled_absolute_error"].mean(),
            "n_origins": len(tuning_origins),
        }
        trial_rows.append(row)
        print(row)

    trials = pd.DataFrame(trial_rows).sort_values("mase")
    trials.to_csv(RESULTS_DIR / f"chronos_search_h{horizon}_trials.csv", index=False)

    print()
    print(trials.to_string(index=False))

    return trials


def run_all_horizons(horizons=(1, 24, 168)):
    """Run the grid search for each horizon, loading the pipeline once."""

    pipeline, device = load_chronos_2_pipeline(device=None)

    all_trials = {}
    for horizon in horizons:
        all_trials[horizon] = run_grid_search(
            horizon, pipeline=pipeline, device=device
        )

    return all_trials


if __name__ == "__main__":
    run_all_horizons()
