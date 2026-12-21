from __future__ import annotations

import json
import logging
import os
import warnings
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from config import (
    CONFIDENCE_THRESHOLD,
    CS2_MAPS,
    FEATURE_COLUMNS,
    MAP_FEATURE_COLUMNS,
    MAP_NAME_TO_ID,
    MODELS_DIR,
    TRAINING_LOOKBACK_DAYS,
    UNDERDOG_CONFIDENCE_THRESHOLD,
)
from feature_engineering import build_feature_frame
from ratings import (
    augment_frame_with_map_ratings,
    augment_frame_with_team_ratings,
    blend_map_elo,
    build_team_map_rating_snapshot,
    build_team_rating_snapshot,
    save_team_map_rating_snapshot,
    save_team_rating_snapshot,
)

try:
    from lightgbm import LGBMClassifier
except ImportError:  # pragma: no cover - depends on local environment
    LGBMClassifier = None

LOGGER = logging.getLogger(__name__)

MODEL_PATH = MODELS_DIR / "cs2_match_predictor.joblib"
METADATA_PATH = MODELS_DIR / "cs2_match_predictor_metadata.json"
MAP_MODEL_PATH = MODELS_DIR / "cs2_map_predictor.joblib"
MAP_METADATA_PATH = MODELS_DIR / "cs2_map_predictor_metadata.json"
# Canonical CSV sources for training. Multi-GB telemetry (billpureskillgg/cs2-2023-11-23)
# is intentionally omitted: the trainer only loads datasets/*.{csv,parquet}.
KAGGLE_DATASET_URLS = (
    "https://www.kaggle.com/datasets/griffindesroches/cs2-hltv-professional-match-statistics-dataset",
    "https://www.kaggle.com/datasets/griffindesroches/cs2-professional-hltv-match-data-time-series",
    "https://www.kaggle.com/datasets/ektarr/counter-strike-pro-matches",
)


@dataclass(slots=True)
class PredictionResult:
    match_id: Any
    team_a: str | None
    team_b: str | None
    predicted_winner: str | None
    probability: float
    should_bet: bool
    edge: float | None
    shap_values: dict[str, float]
    map_predictions: list[dict[str, Any]] = field(default_factory=list)
    series_probability: float | None = None


def _winner_side_probability(team_a_probability: float) -> float:
    probability = float(team_a_probability)
    return probability if probability >= 0.5 else 1.0 - probability


def _winner_side_implied_probability(
    team_a_probability: float, market_implied_probability: float | None
) -> float | None:
    if market_implied_probability is None:
        return None
    return (
        float(market_implied_probability)
        if float(team_a_probability) >= 0.5
        else 1.0 - float(market_implied_probability)
    )


class CS2BettingModel:
    def __init__(
        self,
        feature_columns: list[str] | None = None,
        model_path: Path = MODEL_PATH,
        metadata_path: Path = METADATA_PATH,
    ) -> None:
        self.feature_columns = feature_columns or FEATURE_COLUMNS
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.base_model: Any | None = None
        self.calibrated_model: Any | None = None
        self.metadata: dict[str, Any] = {}

    def load_training_frame(
        self,
        dataset_paths: list[str | Path] | None = None,
        lookback_days: int | None = None,
        preserve_columns: list[str] | None = None,
    ) -> pl.DataFrame:
        discovered_paths = self._resolve_dataset_paths(dataset_paths)
        if not discovered_paths:
            raise FileNotFoundError(
                "No local Kaggle dataset files were found. Download the datasets and place them "
                f"under `datasets/`, `data/`, or the project root. Expected sources: {KAGGLE_DATASET_URLS}"
            )

        prepared_frames: list[pl.DataFrame] = []
        used_sources: list[str] = []
        for path in discovered_paths:
            try:
                raw_frame = self._scan_dataset(path).collect(streaming=True)
                prepared = self.prepare_training_frame(
                    raw_frame,
                    lookback_days=lookback_days,
                    source_name=path.name,
                    preserve_columns=preserve_columns,
                )
            except Exception as exc:
                LOGGER.warning("Skipping dataset %s: %s", path.name, exc)
                continue

            if prepared.is_empty():
                continue

            prepared_frames.append(
                prepared.with_columns(pl.lit(path.name).alias("dataset_source"))
            )
            used_sources.append(path.name)

        if not prepared_frames:
            raise ValueError(
                "The discovered datasets did not contain usable training rows."
            )

        combined = pl.concat(prepared_frames, how="diagonal_relaxed")
        if "match_id" in combined.columns:
            combined = combined.unique(subset=["match_id"], keep="first")

        LOGGER.info(
            "Prepared training frame from %s sources with %s rows.",
            used_sources,
            combined.height,
        )
        return combined

    def prepare_training_frame(
        self,
        frame: pl.DataFrame,
        target_column: str = "label",
        lookback_days: int | None = None,
        source_name: str | None = None,
        preserve_columns: list[str] | None = None,
    ) -> pl.DataFrame:
        if frame.is_empty():
            raise ValueError("Training frame is empty.")

        if (
            all(column in frame.columns for column in self.feature_columns)
            and target_column in frame.columns
        ):
            feature_frame = frame.clone()
        elif {"team1_win_flag", "team1_avg_RATING", "team2_avg_RATING"}.issubset(
            frame.columns
        ):
            feature_frame = self._prepare_reference_dataset(frame)
        elif {"winner_side", "team1_rating_3", "team2_rating_3"}.issubset(
            frame.columns
        ):
            feature_frame = self._prepare_timeseries_dataset(frame)
        else:
            feature_frame = self._derive_feature_frame(
                frame, target_column=target_column
            )

        if target_column != "label" and "label" in feature_frame.columns:
            feature_frame = feature_frame.rename({"label": target_column})

        if target_column not in feature_frame.columns:
            raise ValueError(
                f"Training data in {source_name or 'input frame'} could not be mapped to `{target_column}`."
            )

        feature_frame = augment_frame_with_team_ratings(feature_frame)

        if lookback_days and "match_date" in feature_frame.columns:
            cutoff = _lookback_cutoff_iso(
                feature_frame.get_column("match_date"), lookback_days
            )
            if cutoff:
                filtered = feature_frame.filter(pl.col("match_date") >= cutoff)
                if filtered.is_empty():
                    LOGGER.warning(
                        "Lookback of %s days emptied %s; keeping unfiltered rows.",
                        lookback_days,
                        source_name or "input frame",
                    )
                else:
                    feature_frame = filtered

        cast_expressions = [
            pl.col(column).cast(pl.Float64, strict=False).fill_null(0.0)
            for column in self.feature_columns
            if column in feature_frame.columns
        ]
        cast_expressions.append(
            pl.col(target_column).cast(pl.Int8, strict=False).fill_null(0)
        )
        feature_frame = feature_frame.with_columns(cast_expressions)

        missing = [
            column
            for column in self.feature_columns
            if column not in feature_frame.columns
        ]
        if missing:
            raise ValueError(
                "Training frame is missing required feature columns after preparation: "
                + ", ".join(missing)
            )

        selected_columns = [
            column
            for column in ("match_id", "team_a", "team_b", "match_date")
            if column in feature_frame.columns
        ]
        selected_columns.extend(self.feature_columns)
        selected_columns.append(target_column)
        if preserve_columns:
            selected_columns.extend(
                [
                    column
                    for column in preserve_columns
                    if column in feature_frame.columns and column not in selected_columns
                ]
            )
        return feature_frame.select(selected_columns)

    def train(
        self,
        training_frame: pl.DataFrame | None = None,
        dataset_paths: list[str | Path] | None = None,
        target_column: str = "label",
        lookback_days: int | None = None,
    ) -> dict[str, Any]:
        frame = (
            training_frame
            if training_frame is not None
            else self.load_training_frame(dataset_paths, lookback_days=lookback_days)
        )
        prepared = self.prepare_training_frame(
            frame,
            target_column=target_column,
            lookback_days=lookback_days,
        )

        X = prepared.select(self.feature_columns).to_numpy()
        y = prepared.get_column(target_column).to_numpy()

        class_counts = np.bincount(y.astype(int))
        non_zero_class_counts = class_counts[class_counts > 0]
        if len(non_zero_class_counts) < 2 or non_zero_class_counts.min() < 2:
            raise ValueError(
                "Training requires at least two classes with two samples each."
            )
        calibration_cv = max(2, min(5, int(non_zero_class_counts.min())))

        if "match_date" in prepared.columns:
            chronological = prepared.sort("match_date")
            split_index = max(1, int(len(chronological) * 0.8))
            train_frame = chronological.slice(0, split_index)
            test_frame = chronological.slice(split_index)
            if test_frame.is_empty():
                train_frame, test_frame = chronological.slice(
                    0, len(chronological) - 1
                ), chronological.tail(1)
            X_train = train_frame.select(self.feature_columns).to_numpy()
            y_train = train_frame.get_column(target_column).to_numpy()
            X_test = test_frame.select(self.feature_columns).to_numpy()
            y_test = test_frame.get_column(target_column).to_numpy()
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42,
                stratify=y,
            )

        base_model_eval = self._make_estimator()
        base_model_eval.fit(X_train, y_train)

        calibrated_eval = self._make_calibrator(cv=calibration_cv)
        calibrated_eval.fit(X_train, y_train)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="X does not have valid feature names"
            )
            probabilities = calibrated_eval.predict_proba(X_test)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        evaluation = {
            "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
            "roc_auc": self._safe_roc_auc(y_test, probabilities),
            "log_loss": self._safe_log_loss(y_test, probabilities),
            "brier_score": round(float(brier_score_loss(y_test, probabilities)), 4),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        }
        walk_forward = self._walk_forward_evaluation(
            prepared, target_column=target_column
        )

        self.base_model = self._make_estimator()
        self.base_model.fit(X, y)
        self.calibrated_model = self._make_calibrator(cv=calibration_cv)
        self.calibrated_model.fit(X, y)
        self.metadata = {
            "feature_columns": self.feature_columns,
            "evaluation": evaluation,
            "walk_forward_evaluation": walk_forward,
            "backend": (
                "lightgbm" if LGBMClassifier is not None else "gradient_boosting"
            ),
            "trained_at": date.today().isoformat(),
            "target_column": target_column,
            "lookback_days": lookback_days,
            "training_rows": int(prepared.height),
        }
        self.save()
        save_team_rating_snapshot(build_team_rating_snapshot(prepared))
        map_snapshot = build_team_map_rating_snapshot(prepared)
        if map_snapshot:
            save_team_map_rating_snapshot(map_snapshot)

        LOGGER.info(
            "Model trained with backend=%s metrics=%s",
            self.metadata["backend"],
            evaluation,
        )
        return self.metadata

    def predict(
        self,
        feature_input: pl.DataFrame | list[dict[str, Any]] | dict[str, Any],
        market_implied_probs: list[float] | None = None,
    ) -> list[PredictionResult]:
        self.ensure_loaded()
        feature_frame = self._coerce_prediction_frame(feature_input)
        X = feature_frame.select(self.feature_columns).to_numpy()
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="X does not have valid feature names"
            )
            probabilities = self.calibrated_model.predict_proba(X)[:, 1]
        shap_payload = self._compute_shap_values(X)

        results: list[PredictionResult] = []
        for index, probability in enumerate(probabilities):
            row = feature_frame.row(index, named=True)
            implied_prob = None
            if market_implied_probs and index < len(market_implied_probs):
                implied_prob = market_implied_probs[index]
            elif "market_implied_prob" in row:
                implied_prob = float(row["market_implied_prob"])

            team_a = row.get("team_a")
            team_b = row.get("team_b")
            predicted_winner = team_a if probability >= 0.5 else team_b
            winner_prob = _winner_side_probability(float(probability))
            winner_implied_prob = _winner_side_implied_probability(
                float(probability), implied_prob
            )
            edge = (
                round(float(winner_prob - winner_implied_prob), 4)
                if winner_implied_prob is not None
                else None
            )
            is_big_underdog = (
                winner_implied_prob is not None and winner_implied_prob <= 0.45
            )
            should_bet = bool(
                winner_prob >= CONFIDENCE_THRESHOLD
                or (is_big_underdog and winner_prob >= UNDERDOG_CONFIDENCE_THRESHOLD)
                or (edge is not None and edge >= 0.07)
            )
            results.append(
                PredictionResult(
                    match_id=row.get("match_id"),
                    team_a=team_a,
                    team_b=team_b,
                    predicted_winner=predicted_winner,
                    probability=round(float(probability), 4),
                    should_bet=should_bet,
                    edge=edge,
                    shap_values=shap_payload[index],
                )
            )
        return results

    def save(self) -> None:
        if self.base_model is None or self.calibrated_model is None:
            raise ValueError("No trained model is available to save.")

        payload = {
            "base_model": self.base_model,
            "calibrated_model": self.calibrated_model,
            "metadata": self.metadata,
        }
        joblib.dump(payload, self.model_path)
        self.metadata_path.write_text(
            json.dumps(self.metadata, indent=2), encoding="utf-8"
        )

    def load(self) -> None:
        payload = joblib.load(self.model_path)
        self.base_model = payload["base_model"]
        self.calibrated_model = payload["calibrated_model"]
        self.metadata = payload.get("metadata", {})
        stored_features = self.metadata.get("feature_columns")
        if isinstance(stored_features, list) and stored_features:
            self.feature_columns = list(stored_features)

    def ensure_loaded(self) -> None:
        if self.base_model is None or self.calibrated_model is None:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    "No trained model artifact found. Train the model first with local Kaggle data."
                )
            self.load()

    def _make_estimator(self) -> Any:
        if LGBMClassifier is not None:
            # Prefer explicit thread cap from env (weekly systemd job sets this)
            # so walk-forward folds don't thrash a small VPS with n_jobs=-1.
            thread_raw = os.getenv("LGBM_NUM_THREADS") or os.getenv("CS2_TRAIN_THREADS")
            try:
                n_jobs = max(1, int(thread_raw)) if thread_raw else -1
            except ValueError:
                n_jobs = -1
            return LGBMClassifier(
                objective="binary",
                metric="binary_logloss",
                learning_rate=0.03,
                n_estimators=600,
                num_leaves=31,
                max_depth=-1,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_alpha=0.1,
                reg_lambda=0.5,
                random_state=42,
                n_jobs=n_jobs,
                force_col_wise=True,
                verbosity=-1,
            )

        LOGGER.warning(
            "lightgbm is not installed; falling back to GradientBoostingClassifier for local tests."
        )
        return GradientBoostingClassifier(
            learning_rate=0.05,
            max_depth=6,
            n_estimators=300,
            subsample=0.9,
            random_state=42,
        )

    def _make_calibrator(self, cv: int) -> CalibratedClassifierCV:
        estimator = clone(self._make_estimator())
        try:
            return CalibratedClassifierCV(estimator=estimator, method="isotonic", cv=cv)
        except TypeError:  # pragma: no cover - compatibility fallback
            return CalibratedClassifierCV(
                base_estimator=estimator, method="isotonic", cv=cv
            )

    @staticmethod
    def _safe_roc_auc(y_true: np.ndarray, probabilities: np.ndarray) -> float | None:
        classes = np.unique(y_true.astype(int))
        if len(classes) < 2:
            return None
        return round(float(roc_auc_score(y_true, probabilities)), 4)

    @staticmethod
    def _safe_log_loss(y_true: np.ndarray, probabilities: np.ndarray) -> float:
        return round(float(log_loss(y_true, probabilities, labels=[0, 1])), 4)

    def _walk_forward_evaluation(
        self,
        prepared: pl.DataFrame,
        *,
        target_column: str,
    ) -> dict[str, Any] | None:
        if prepared.is_empty() or "match_date" not in prepared.columns:
            return None

        chronological = prepared.sort("match_date")
        total_rows = chronological.height
        if total_rows < 400:
            return None

        min_train_rows = max(250, int(total_rows * 0.4))
        test_window = max(100, int(total_rows * 0.15))
        max_folds = 4 if total_rows >= 10_000 else 5
        folds: list[dict[str, Any]] = []
        start_index = min_train_rows

        while start_index < total_rows and len(folds) < max_folds:
            test_end = min(total_rows, start_index + test_window)
            train_frame = chronological.slice(0, start_index)
            test_frame = chronological.slice(start_index, test_end - start_index)
            if train_frame.is_empty() or test_frame.is_empty():
                break

            y_train = train_frame.get_column(target_column).to_numpy()
            train_class_counts = np.bincount(y_train.astype(int))
            train_non_zero = train_class_counts[train_class_counts > 0]
            if len(train_non_zero) < 2 or train_non_zero.min() < 2:
                start_index = test_end
                continue

            calibration_cv = max(2, min(5, int(train_non_zero.min())))
            estimator = self._make_calibrator(cv=calibration_cv)
            estimator.fit(
                train_frame.select(self.feature_columns).to_numpy(),
                y_train,
            )

            X_test = test_frame.select(self.feature_columns).to_numpy()
            y_test = test_frame.get_column(target_column).to_numpy()
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message="X does not have valid feature names"
                )
                probabilities = estimator.predict_proba(X_test)[:, 1]
            predictions = (probabilities >= 0.5).astype(int)

            test_dates = [
                str(value)
                for value in test_frame.get_column("match_date").to_list()
                if value is not None
            ]
            fold_metrics = {
                "train_rows": int(train_frame.height),
                "test_rows": int(test_frame.height),
                "train_end": str(train_frame.get_column("match_date")[-1]),
                "test_start": test_dates[0] if test_dates else None,
                "test_end": test_dates[-1] if test_dates else None,
                "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
                "roc_auc": self._safe_roc_auc(y_test, probabilities),
                "log_loss": self._safe_log_loss(y_test, probabilities),
                "brier_score": round(
                    float(brier_score_loss(y_test, probabilities)), 4
                ),
            }
            folds.append(fold_metrics)
            start_index = test_end

        if not folds:
            return None

        total_test_rows = sum(int(fold["test_rows"]) for fold in folds) or 1

        def weighted_average(metric: str) -> float | None:
            weighted_sum = 0.0
            weight_total = 0
            for fold in folds:
                value = fold.get(metric)
                if value is None:
                    continue
                weight = int(fold["test_rows"])
                weighted_sum += float(value) * weight
                weight_total += weight
            if weight_total == 0:
                return None
            return round(weighted_sum / weight_total, 4)

        return {
            "summary": {
                "folds": len(folds),
                "total_test_rows": total_test_rows,
                "accuracy": weighted_average("accuracy"),
                "roc_auc": weighted_average("roc_auc"),
                "log_loss": weighted_average("log_loss"),
                "brier_score": weighted_average("brier_score"),
            },
            "folds": folds,
        }

    def _coerce_prediction_frame(
        self,
        feature_input: pl.DataFrame | list[dict[str, Any]] | dict[str, Any],
    ) -> pl.DataFrame:
        if isinstance(feature_input, pl.DataFrame):
            frame = feature_input.clone()
        elif isinstance(feature_input, dict):
            frame = self._frame_from_dict(feature_input)
        elif isinstance(feature_input, list):
            frame = pl.DataFrame(feature_input, strict=False)
        else:
            raise TypeError("Unsupported prediction input type.")

        if not all(column in frame.columns for column in self.feature_columns):
            if isinstance(feature_input, dict):
                frame = build_feature_frame([feature_input])
            elif isinstance(feature_input, list):
                frame = build_feature_frame(feature_input)

        missing = [
            column for column in self.feature_columns if column not in frame.columns
        ]
        if missing:
            raise ValueError(
                "Prediction frame is missing required feature columns: "
                + ", ".join(missing)
            )

        return frame.with_columns(
            [
                pl.col(column).cast(pl.Float64, strict=False).fill_null(0.0)
                for column in self.feature_columns
            ]
        )

    def _compute_shap_values(self, X: np.ndarray) -> list[dict[str, float]]:
        if hasattr(self.base_model, "predict"):
            try:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore", message="X does not have valid feature names"
                    )
                    contributions = self.base_model.predict(X, pred_contrib=True)
                return self._format_lightgbm_contributions(contributions)
            except TypeError:
                pass
            except Exception as exc:  # pragma: no cover - defensive
                LOGGER.debug("LightGBM contribution extraction failed: %s", exc)

        importances = getattr(self.base_model, "feature_importances_", None)
        if importances is None:
            return [
                {column: 0.0 for column in self.feature_columns} for _ in range(len(X))
            ]

        total = float(np.sum(importances)) or 1.0
        normalized = np.asarray(importances, dtype=float) / total
        approximated = []
        for row in X:
            approximated.append(
                {
                    column: round(float(value * weight), 6)
                    for column, value, weight in zip(
                        self.feature_columns, row, normalized, strict=False
                    )
                }
            )
        return approximated

    def _format_lightgbm_contributions(
        self, contributions: Any
    ) -> list[dict[str, float]]:
        array = np.asarray(contributions)
        if array.ndim == 1:
            array = array.reshape(1, -1)

        shaped = []
        for row in array:
            values = row[: len(self.feature_columns)]
            shaped.append(
                {
                    column: round(float(value), 6)
                    for column, value in zip(self.feature_columns, values, strict=False)
                }
            )
        return shaped

    def _prepare_reference_dataset(self, frame: pl.DataFrame) -> pl.DataFrame:
        player_rating_team1 = [f"team1_player_{index}_RATING" for index in range(1, 6)]
        player_rating_team2 = [f"team2_player_{index}_RATING" for index in range(1, 6)]

        prepared = frame.with_columns(
            pl.col("date")
            .cast(pl.Utf8, strict=False)
            .str.slice(0, 10)
            .alias("match_date"),
            pl.col("team1_name").cast(pl.Utf8, strict=False).alias("team_a"),
            pl.col("team2_name").cast(pl.Utf8, strict=False).alias("team_b"),
            pl.col("team1_win_flag")
            .cast(pl.Int8, strict=False)
            .fill_null(0)
            .alias("label"),
            pl.col("diff_avg_RATING")
            .cast(pl.Float64, strict=False)
            .fill_null(0.0)
            .alias("team_rating_diff_3m"),
            (
                self._top2_average_expr(player_rating_team1)
                - self._top2_average_expr(player_rating_team2)
            ).alias("top2_player_rating_diff_3m"),
            pl.col("diff_avg_ADR")
            .cast(pl.Float64, strict=False)
            .fill_null(0.0)
            .alias("adr_diff_3m"),
            pl.col("diff_avg_ADR")
            .cast(pl.Float64, strict=False)
            .fill_null(0.0)
            .alias("adr_diff_6m"),
            pl.col("kdr_advantage")
            .cast(pl.Float64, strict=False)
            .fill_null(0.0)
            .alias("kd_diff_3m"),
            self._reference_map_pool_diff_expr().alias("map_win_pct_diff_veto"),
            (
                pl.col("diff_past3").cast(pl.Float64, strict=False).fill_null(0.0)
                / 100.0
            ).alias("recent_form_win_pct_diff"),
            pl.lit(0.0).alias("opening_duel_win_pct_diff"),
            pl.lit(0.0).alias("utility_damage_diff"),
            (
                pl.col("diff_head2head_percentage")
                .cast(pl.Float64, strict=False)
                .fill_null(0.0)
                / 100.0
            ).alias("h2h_map_pool_win_pct_diff"),
            (
                self._winrate_tier_expr("team2_totalwinrate")
                - self._winrate_tier_expr("team1_totalwinrate")
            ).alias("ranking_tier_diff"),
            (
                -pl.col("diff_rating_std").cast(pl.Float64, strict=False).fill_null(0.0)
                * 100.0
            ).alias("roster_stability_diff_days"),
            pl.col("diff_avg_KPR")
            .cast(pl.Float64, strict=False)
            .fill_null(0.0)
            .alias("player_kpr_diff"),
            pl.lit(0.0).alias("player_hs_pct_diff"),
            pl.lit(0.0).alias("player_clutch_win_pct_diff"),
            pl.col("star_player_advantage")
            .cast(pl.Float64, strict=False)
            .fill_null(0.0)
            .alias("player_impact_diff"),
            (
                self._depth_average_expr(player_rating_team1, 2)
                - self._depth_average_expr(player_rating_team2, 2)
            ).alias("player_rating_depth_diff"),
            (
                pl.col("team2_rating_std").cast(pl.Float64, strict=False).fill_null(0.0)
                - pl.col("team1_rating_std").cast(pl.Float64, strict=False).fill_null(0.0)
            ).alias("lineup_balance_diff"),
            self._safe_ratio(
                "team1_avg_RATING", "team2_avg_RATING", "team_rating_ratio_3m"
            ),
            self._safe_ratio("team1_avg_ADR", "team2_avg_ADR", "adr_ratio_3m"),
        ).with_columns(
            (
                (pl.col("top2_player_rating_diff_3m") + pl.col("player_kpr_diff"))
                * (1.0 + pl.col("player_impact_diff"))
            ).alias("firepower_interaction"),
            (
                (pl.col("map_win_pct_diff_veto") + pl.col("recent_form_win_pct_diff"))
                * (1.0 + pl.col("h2h_map_pool_win_pct_diff"))
            ).alias("map_edge_interaction"),
        )

        return prepared

    def _prepare_timeseries_dataset(self, frame: pl.DataFrame) -> pl.DataFrame:
        available = set(frame.columns)

        def optional_float(name: str) -> pl.Expr:
            if name in available:
                return pl.col(name).cast(pl.Float64, strict=False)
            return pl.lit(None, dtype=pl.Float64)

        base = frame.with_columns(
            (
                pl.col("team1_rating_3").cast(pl.Float64, strict=False).fill_null(0.0)
                - pl.col("team2_rating_3").cast(pl.Float64, strict=False).fill_null(0.0)
            ).alias("_diff_rating_3"),
            (
                pl.col("team1_roll5_rating_3")
                .cast(pl.Float64, strict=False)
                .fill_null(0.0)
                - pl.col("team2_roll5_rating_3")
                .cast(pl.Float64, strict=False)
                .fill_null(0.0)
            ).alias("_diff_roll5_rating_3"),
            (
                pl.col("team1_adr").cast(pl.Float64, strict=False).fill_null(0.0)
                - pl.col("team2_adr").cast(pl.Float64, strict=False).fill_null(0.0)
            ).alias("_diff_adr"),
            (
                pl.col("team1_roll5_adr").cast(pl.Float64, strict=False).fill_null(0.0)
                - pl.col("team2_roll5_adr")
                .cast(pl.Float64, strict=False)
                .fill_null(0.0)
            ).alias("_diff_roll5_adr"),
            (
                pl.col("team1_swing_pct").cast(pl.Float64, strict=False).fill_null(0.0)
                - pl.col("team2_swing_pct")
                .cast(pl.Float64, strict=False)
                .fill_null(0.0)
            ).alias("_diff_swing_pct"),
        )

        prepared = (
            base.with_columns(
                pl.col("date")
                .cast(pl.Utf8, strict=False)
                .str.slice(0, 10)
                .alias("match_date"),
                pl.col("detailed_stats_url")
                .cast(pl.Utf8, strict=False)
                .alias("match_id"),
                pl.col("team1_name").cast(pl.Utf8, strict=False).alias("team_a"),
                pl.col("team2_name").cast(pl.Utf8, strict=False).alias("team_b"),
                pl.when(pl.col("winner_side") == "team1")
                .then(1)
                .otherwise(0)
                .alias("label"),
                pl.coalesce(
                    [
                        optional_float("diff_rating_3"),
                        pl.col("_diff_rating_3"),
                    ]
                )
                .fill_null(0.0)
                .alias("team_rating_diff_3m"),
                pl.coalesce(
                    [
                        optional_float("diff_roll5_rating_3"),
                        pl.col("_diff_roll5_rating_3"),
                        pl.col("_diff_rating_3"),
                    ]
                ).alias("top2_player_rating_diff_3m"),
                pl.coalesce(
                    [
                        optional_float("diff_adr"),
                        pl.col("_diff_adr"),
                    ]
                )
                .fill_null(0.0)
                .alias("adr_diff_3m"),
                pl.coalesce(
                    [
                        optional_float("diff_roll5_adr"),
                        pl.col("_diff_roll5_adr"),
                        pl.col("_diff_adr"),
                    ]
                ).alias("adr_diff_6m"),
                (
                    self._safe_ratio_expr(
                        pl.col("team1_kills")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0),
                        pl.col("team1_deaths")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0),
                    )
                    - self._safe_ratio_expr(
                        pl.col("team2_kills")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0),
                        pl.col("team2_deaths")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0),
                    )
                ).alias("kd_diff_3m"),
                pl.lit(0.0).alias("map_win_pct_diff_veto"),
                pl.coalesce(
                    [
                        optional_float("diff_roll5_rating_3"),
                        pl.col("_diff_roll5_rating_3"),
                        pl.col("_diff_rating_3"),
                    ]
                )
                .fill_null(0.0)
                .alias("recent_form_win_pct_diff"),
                (
                    self._safe_ratio_expr(
                        pl.col("team1_opening_kills")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0),
                        pl.col("team1_opening_kills")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0)
                        + pl.col("team1_opening_deaths")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0),
                    )
                    - self._safe_ratio_expr(
                        pl.col("team2_opening_kills")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0),
                        pl.col("team2_opening_kills")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0)
                        + pl.col("team2_opening_deaths")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0),
                    )
                ).alias("opening_duel_win_pct_diff"),
                pl.coalesce(
                    [
                        optional_float("diff_swing_pct"),
                        pl.col("_diff_swing_pct"),
                    ]
                )
                .fill_null(0.0)
                .alias("utility_damage_diff"),
                pl.lit(0.0).alias("h2h_map_pool_win_pct_diff"),
                pl.lit(0.0).alias("ranking_tier_diff"),
                pl.lit(0.0).alias("roster_stability_diff_days"),
                (
                    self._safe_ratio_expr(
                        pl.col("team1_kills")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0),
                        pl.col("team1_kills")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0)
                        + pl.col("team1_deaths")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0),
                    )
                    - self._safe_ratio_expr(
                        pl.col("team2_kills")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0),
                        pl.col("team2_kills")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0)
                        + pl.col("team2_deaths")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0),
                    )
                ).alias("player_kpr_diff"),
                pl.lit(0.0).alias("player_hs_pct_diff"),
                (
                    self._safe_ratio_expr(
                        pl.col("team1_clutches_won")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0),
                        pl.col("team1_clutches_won")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0)
                        + pl.col("team2_clutches_won")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0),
                    )
                    - self._safe_ratio_expr(
                        pl.col("team2_clutches_won")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0),
                        pl.col("team1_clutches_won")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0)
                        + pl.col("team2_clutches_won")
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0),
                    )
                ).alias("player_clutch_win_pct_diff"),
                pl.coalesce(
                    [
                        optional_float("diff_rating_3"),
                        pl.col("_diff_rating_3"),
                    ]
                )
                .fill_null(0.0)
                .alias("player_impact_diff"),
                pl.lit(0.0).alias("player_rating_depth_diff"),
                pl.lit(0.0).alias("lineup_balance_diff"),
                self._safe_ratio(
                    "team1_rating_3", "team2_rating_3", "team_rating_ratio_3m"
                ),
                self._safe_ratio("team1_adr", "team2_adr", "adr_ratio_3m"),
            )
            .with_columns(
                (
                    (pl.col("top2_player_rating_diff_3m") + pl.col("player_kpr_diff"))
                    * (1.0 + pl.col("player_impact_diff"))
                ).alias("firepower_interaction"),
                (
                    (
                        pl.col("map_win_pct_diff_veto")
                        + pl.col("recent_form_win_pct_diff")
                    )
                    * (1.0 + pl.col("h2h_map_pool_win_pct_diff"))
                ).alias("map_edge_interaction"),
            )
            .drop(
                [
                    "_diff_rating_3",
                    "_diff_roll5_rating_3",
                    "_diff_adr",
                    "_diff_roll5_adr",
                    "_diff_swing_pct",
                ],
                strict=False,
            )
        )

        return prepared

    @staticmethod
    def _top2_average_expr(columns: list[str]) -> pl.Expr:
        return (
            pl.concat_list(
                [
                    pl.col(column).cast(pl.Float64, strict=False).fill_null(0.0)
                    for column in columns
                ]
            )
            .list.sort(descending=True)
            .list.slice(0, 2)
            .list.mean()
        )

    @staticmethod
    def _depth_average_expr(columns: list[str], start_index: int) -> pl.Expr:
        return (
            pl.concat_list(
                [
                    pl.col(column).cast(pl.Float64, strict=False).fill_null(0.0)
                    for column in columns
                ]
            )
            .list.sort(descending=True)
            .list.slice(start_index)
            .list.mean()
        )

    def _reference_map_pool_diff_expr(self) -> pl.Expr:
        map_names = [
            "mirage",
            "inferno",
            "nuke",
            "dust2",
            "overpass",
            "train",
            "ancient",
            "vertigo",
            "anubis",
        ]
        struct_columns = ["team1_map", "team2_map", "decider_map"]
        for map_name in map_names:
            struct_columns.extend([f"team1_{map_name}", f"team2_{map_name}"])

        def compute_map_diff(row: dict[str, Any]) -> float:
            selected_diffs: list[float] = []
            for key in ("team1_map", "team2_map", "decider_map"):
                map_name = str(row.get(key) or "").strip().lower()
                if not map_name:
                    continue
                team1_value = row.get(f"team1_{map_name}")
                team2_value = row.get(f"team2_{map_name}")
                if team1_value is None or team2_value is None:
                    continue
                selected_diffs.append(float(team1_value) - float(team2_value))

            if not selected_diffs:
                for map_name in map_names:
                    team1_value = row.get(f"team1_{map_name}")
                    team2_value = row.get(f"team2_{map_name}")
                    if team1_value is None or team2_value is None:
                        continue
                    selected_diffs.append(float(team1_value) - float(team2_value))

            return (
                float(sum(selected_diffs) / len(selected_diffs))
                if selected_diffs
                else 0.0
            )

        return pl.struct(struct_columns).map_elements(
            compute_map_diff, return_dtype=pl.Float64
        )

    @staticmethod
    def _winrate_tier_expr(column: str) -> pl.Expr:
        metric = pl.col(column).cast(pl.Float64, strict=False).fill_null(0.5)
        return (
            pl.when(metric >= 0.70)
            .then(1.0)
            .when(metric >= 0.60)
            .then(2.0)
            .when(metric >= 0.50)
            .then(3.0)
            .otherwise(4.0)
        )

    @staticmethod
    def _safe_ratio_expr(numerator: pl.Expr, denominator: pl.Expr) -> pl.Expr:
        return (
            pl.when(denominator.abs() > 1e-6)
            .then(numerator / denominator)
            .otherwise(0.0)
        )

    def _derive_feature_frame(
        self, frame: pl.DataFrame, target_column: str
    ) -> pl.DataFrame:
        aliases = {
            "team_rating_diff_3m": [
                ("team_rating_diff_3m",),
                ("team_a_rating_3m", "team_b_rating_3m"),
                ("team1_rating_3m", "team2_rating_3m"),
            ],
            "top2_player_rating_diff_3m": [
                ("top2_player_rating_diff_3m",),
                ("team_a_top2_player_rating_3m", "team_b_top2_player_rating_3m"),
                ("team1_top2_player_rating_3m", "team2_top2_player_rating_3m"),
            ],
            "adr_diff_3m": [
                ("adr_diff_3m",),
                ("team_a_adr_3m", "team_b_adr_3m"),
                ("team1_adr_3m", "team2_adr_3m"),
            ],
            "adr_diff_6m": [
                ("adr_diff_6m",),
                ("team_a_adr_6m", "team_b_adr_6m"),
                ("team1_adr_6m", "team2_adr_6m"),
            ],
            "kd_diff_3m": [
                ("kd_diff_3m",),
                ("team_a_kd_3m", "team_b_kd_3m"),
                ("team1_kd_3m", "team2_kd_3m"),
            ],
            "map_win_pct_diff_veto": [
                ("map_win_pct_diff_veto",),
                ("team_a_veto_map_win_pct", "team_b_veto_map_win_pct"),
            ],
            "recent_form_win_pct_diff": [
                ("recent_form_win_pct_diff",),
                ("team_a_recent_form_win_pct", "team_b_recent_form_win_pct"),
            ],
            "opening_duel_win_pct_diff": [
                ("opening_duel_win_pct_diff",),
                ("team_a_opening_duel_win_pct", "team_b_opening_duel_win_pct"),
            ],
            "utility_damage_diff": [
                ("utility_damage_diff",),
                ("team_a_utility_damage", "team_b_utility_damage"),
            ],
            "h2h_map_pool_win_pct_diff": [
                ("h2h_map_pool_win_pct_diff",),
                ("team_a_h2h_map_pool_win_pct", "team_b_h2h_map_pool_win_pct"),
            ],
            "ranking_tier_diff": [
                ("ranking_tier_diff",),
                ("team_b_ranking_tier", "team_a_ranking_tier"),
            ],
            "roster_stability_diff_days": [
                ("roster_stability_diff_days",),
                ("team_a_roster_stability_days", "team_b_roster_stability_days"),
            ],
            "player_kpr_diff": [
                ("player_kpr_diff",),
                ("team_a_player_kpr", "team_b_player_kpr"),
            ],
            "player_hs_pct_diff": [
                ("player_hs_pct_diff",),
                ("team_a_player_hs_pct", "team_b_player_hs_pct"),
            ],
            "player_clutch_win_pct_diff": [
                ("player_clutch_win_pct_diff",),
                ("team_a_player_clutch_win_pct", "team_b_player_clutch_win_pct"),
            ],
            "player_impact_diff": [
                ("player_impact_diff",),
                ("team_a_player_impact", "team_b_player_impact"),
            ],
            "player_rating_depth_diff": [
                ("player_rating_depth_diff",),
            ],
            "lineup_balance_diff": [
                ("lineup_balance_diff",),
            ],
            "team_elo_diff": [
                ("team_elo_diff",),
            ],
            "team_elo_form_diff": [
                ("team_elo_form_diff",),
            ],
        }

        derived = frame.clone()
        for feature_name, candidates in aliases.items():
            if feature_name in derived.columns:
                continue
            for candidate in candidates:
                if len(candidate) == 1 and candidate[0] in derived.columns:
                    derived = derived.with_columns(
                        pl.col(candidate[0])
                        .cast(pl.Float64, strict=False)
                        .fill_null(0.0)
                        .alias(feature_name)
                    )
                    break
                if len(candidate) == 2 and all(
                    column in derived.columns for column in candidate
                ):
                    derived = derived.with_columns(
                        (
                            pl.col(candidate[0])
                            .cast(pl.Float64, strict=False)
                            .fill_null(0.0)
                            - pl.col(candidate[1])
                            .cast(pl.Float64, strict=False)
                            .fill_null(0.0)
                        ).alias(feature_name)
                    )
                    break

        ratio_expressions = []
        if "team_rating_ratio_3m" not in derived.columns and all(
            column in derived.columns
            for column in ("team_a_rating_3m", "team_b_rating_3m")
        ):
            ratio_expressions.append(
                self._safe_ratio(
                    "team_a_rating_3m", "team_b_rating_3m", "team_rating_ratio_3m"
                )
            )
        if "adr_ratio_3m" not in derived.columns and all(
            column in derived.columns for column in ("team_a_adr_3m", "team_b_adr_3m")
        ):
            ratio_expressions.append(
                self._safe_ratio("team_a_adr_3m", "team_b_adr_3m", "adr_ratio_3m")
            )
        if ratio_expressions:
            derived = derived.with_columns(ratio_expressions)

        if "firepower_interaction" not in derived.columns and all(
            column in derived.columns
            for column in (
                "top2_player_rating_diff_3m",
                "player_kpr_diff",
                "player_impact_diff",
            )
        ):
            derived = derived.with_columns(
                (
                    (pl.col("top2_player_rating_diff_3m") + pl.col("player_kpr_diff"))
                    * (1.0 + pl.col("player_impact_diff"))
                ).alias("firepower_interaction")
            )
        if "map_edge_interaction" not in derived.columns and all(
            column in derived.columns
            for column in (
                "map_win_pct_diff_veto",
                "recent_form_win_pct_diff",
                "h2h_map_pool_win_pct_diff",
            )
        ):
            derived = derived.with_columns(
                (
                    (
                        pl.col("map_win_pct_diff_veto")
                        + pl.col("recent_form_win_pct_diff")
                    )
                    * (1.0 + pl.col("h2h_map_pool_win_pct_diff"))
                ).alias("map_edge_interaction")
            )

        missing_features = [
            feature_name
            for feature_name in FEATURE_COLUMNS
            if feature_name not in derived.columns
        ]
        if missing_features:
            derived = derived.with_columns(
                [pl.lit(0.0).alias(feature_name) for feature_name in missing_features]
            )

        if target_column in derived.columns and target_column != "label":
            derived = derived.rename({target_column: "label"})

        return derived

    @staticmethod
    def _safe_ratio(numerator: str, denominator: str, alias: str) -> pl.Expr:
        return (
            pl.when(pl.col(denominator).cast(pl.Float64, strict=False).abs() > 1e-6)
            .then(
                pl.col(numerator).cast(pl.Float64, strict=False)
                / pl.col(denominator).cast(pl.Float64, strict=False)
            )
            .otherwise(0.0)
            .alias(alias)
        )

    @staticmethod
    def _frame_from_dict(payload: dict[str, Any]) -> pl.DataFrame:
        if any(key in payload for key in ("team_a", "team_b", "veto_maps", "h2h")):
            return build_feature_frame([payload])
        return pl.DataFrame([payload], strict=False)

    @staticmethod
    def _resolve_dataset_paths(dataset_paths: list[str | Path] | None) -> list[Path]:
        if dataset_paths:
            return [Path(path) for path in dataset_paths if Path(path).exists()]

        patterns = [
            "datasets/*.csv",
            "datasets/*.parquet",
            "data/*.csv",
            "data/*.parquet",
            "*cs2*.csv",
            "*cs2*.parquet",
        ]
        discovered: list[Path] = []
        for pattern in patterns:
            discovered.extend(Path.cwd().glob(pattern))
        resolved = sorted({path.resolve() for path in discovered if path.is_file()})

        path_by_name = {path.name: path for path in resolved}
        preferred_pairs = [
            "cs2_newestcombinedmatches_team1_reference_reduced.csv",
            "newest_ts_ds.csv",
        ]
        if all(name in path_by_name for name in preferred_pairs):
            return [path_by_name[name] for name in preferred_pairs]

        preferred_names = preferred_pairs + [
            "cs2_newestcombinedmatches.csv",
            "updated_ts_cs_data.csv",
        ]
        preferred_paths = [
            path_by_name[name] for name in preferred_names if name in path_by_name
        ]
        if preferred_paths:
            return preferred_paths

        return resolved

    @staticmethod
    def _scan_dataset(path: Path) -> pl.LazyFrame:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return pl.scan_csv(path, infer_schema_length=10000)
        if suffix == ".parquet":
            return pl.scan_parquet(path)
        raise ValueError(f"Unsupported dataset format: {path}")


def _lookback_cutoff_iso(match_dates: pl.Series, lookback_days: int) -> str | None:
    """Return YYYY-MM-DD cutoff relative to the latest training date.

    Kaggle dumps lag wall-clock time. Cutting against date.today() empties the
    frame as soon as the newest row is older than TRAINING_LOOKBACK_DAYS.
    """
    dates = match_dates.drop_nulls()
    if dates.len() == 0:
        return None
    latest_raw = str(dates.max())[:10]
    try:
        latest = date.fromisoformat(latest_raw)
    except ValueError:
        latest = date.today()
    if latest > date.today():
        latest = date.today()
    return (latest - timedelta(days=int(lookback_days))).isoformat()


def _normalize_series_probabilities(
    map_win_probs: list[float], best_of: int
) -> tuple[float, ...]:
    if not map_win_probs:
        return tuple()
    capped_best_of = max(1, int(best_of or 1))
    normalized = [min(max(float(prob), 0.001), 0.999) for prob in map_win_probs]
    if len(normalized) < capped_best_of:
        avg = sum(normalized) / len(normalized)
        normalized.extend([avg] * (capped_best_of - len(normalized)))
    return tuple(normalized[:capped_best_of])


def series_win_probability(map_win_probs: list[float], best_of: int) -> float:
    """Return the probability that team A wins a Bo{best_of} series.

    Uses exact combinatorics: team A needs ceil(best_of/2) map wins.
    Works for Bo1, Bo2, Bo3, Bo5 (and any other odd/even value).
    """
    probs = _normalize_series_probabilities(map_win_probs, best_of)
    if not probs:
        return 0.5
    if best_of == 1:
        return float(probs[0])

    maps_needed = (best_of + 1) // 2

    # Use a simple recursive memoised approach for clarity and correctness.
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def _dp(map_idx: int, a_wins: int, b_wins: int) -> float:
        if a_wins == maps_needed:
            return 1.0
        if b_wins == maps_needed:
            return 0.0
        if map_idx >= best_of:
            # All maps played in a Bo-even format; winner is whoever has more.
            return 1.0 if a_wins > b_wins else (0.5 if a_wins == b_wins else 0.0)
        p = probs[map_idx]
        return p * _dp(map_idx + 1, a_wins + 1, b_wins) + (1 - p) * _dp(
            map_idx + 1, a_wins, b_wins + 1
        )

    result = _dp(0, 0, 0)
    _dp.cache_clear()
    return round(result, 4)


def series_scoreline_distribution(
    map_win_probs: list[float], best_of: int
) -> dict[str, float]:
    """Return terminal series scoreline probabilities keyed as "teamA-teamB"."""
    probs = _normalize_series_probabilities(map_win_probs, best_of)
    if not probs:
        return {}

    capped_best_of = max(1, int(best_of or 1))
    maps_needed = (capped_best_of + 1) // 2
    distribution: dict[str, float] = {}

    def _walk(map_idx: int, a_wins: int, b_wins: int, weight: float) -> None:
        if maps_needed and (a_wins >= maps_needed or b_wins >= maps_needed):
            key = f"{a_wins}-{b_wins}"
            distribution[key] = distribution.get(key, 0.0) + weight
            return
        if map_idx >= capped_best_of:
            key = f"{a_wins}-{b_wins}"
            distribution[key] = distribution.get(key, 0.0) + weight
            return
        p_win = probs[map_idx]
        _walk(map_idx + 1, a_wins + 1, b_wins, weight * p_win)
        _walk(map_idx + 1, a_wins, b_wins + 1, weight * (1.0 - p_win))

    _walk(0, 0, 0, 1.0)
    total = sum(distribution.values())
    if total <= 1e-12:
        return {}
    return {key: round(value / total, 4) for key, value in distribution.items()}


class MapLevelModel(CS2BettingModel):
    """Per-map win probability model.

    Trained on expanded rows (one per map per match) with the extra
    map-specific features defined in MAP_FEATURE_COLUMNS.  Saved and loaded
    independently from the match-level model.
    """

    def __init__(self) -> None:
        super().__init__(
            feature_columns=MAP_FEATURE_COLUMNS,
            model_path=MAP_MODEL_PATH,
            metadata_path=MAP_METADATA_PATH,
        )

    # ── Training ──────────────────────────────────────────────────────────────

    def load_training_frame(
        self,
        dataset_paths: list[str | Path] | None = None,
        lookback_days: int | None = None,
    ) -> pl.DataFrame:
        """Load match-level training data, then expand into per-map rows.

        The raw Kaggle datasets contain match-level rows only — they don't have
        map_id / team_a_map_win_pct / etc.  We must therefore:
          1. Load and validate using the base FEATURE_COLUMNS (not MAP_FEATURE_COLUMNS).
          2. Expand each match row into one row per CS2 map.
          3. Return the expanded frame; CS2BettingModel.train() will then call
             prepare_training_frame() on it, which at that point has all MAP_FEATURE_COLUMNS.

        The trick: temporarily borrow a plain CS2BettingModel (with base feature_columns)
        to do the loading step so that prepare_training_frame() validates against the
        right column set.
        """
        loader = CS2BettingModel(
            feature_columns=FEATURE_COLUMNS,
            model_path=self.model_path,
            metadata_path=self.metadata_path,
        )
        match_frame = loader.load_training_frame(
            dataset_paths=dataset_paths,
            lookback_days=lookback_days,
            preserve_columns=self._map_training_source_columns(),
        )
        match_frame = augment_frame_with_map_ratings(match_frame)
        return self._expand_to_map_rows(match_frame)

    @staticmethod
    def _map_training_source_columns() -> list[str]:
        columns = ["team1_map", "team2_map", "decider_map"]
        for map_name in CS2_MAPS:
            columns.extend(
                [
                    f"team1_{map_name}",
                    f"team2_{map_name}",
                    f"team1_{map_name}_played",
                    f"team2_{map_name}_played",
                ]
            )
        return columns

    def _expand_to_map_rows(self, match_frame: pl.DataFrame) -> pl.DataFrame:
        """Replicate each match row for every map in CS2_MAPS, injecting map features.

        For datasets that carry per-map win rates (columns like team1_mirage,
        team2_mirage, …) we use the real values; otherwise we fill with 0.0 and
        let the match-level features carry the signal.
        """
        rows: list[dict[str, Any]] = []
        for base in match_frame.to_dicts():
            for map_name in CS2_MAPS:
                a_col = f"team1_{map_name}"
                b_col = f"team2_{map_name}"
                a_wp = float(base.get(a_col) or 0.0)
                b_wp = float(base.get(b_col) or 0.0)
                diff = a_wp - b_wp
                ratio = a_wp / b_wp if b_wp > 1e-6 else 0.0
                a_played_col = f"team1_{map_name}_played"
                b_played_col = f"team2_{map_name}_played"
                a_dynamic_col = f"team1_{map_name}_elo_dynamic"
                b_dynamic_col = f"team2_{map_name}_elo_dynamic"
                a_form_col = f"team1_{map_name}_form_dynamic"
                b_form_col = f"team2_{map_name}_form_dynamic"
                a_games = float(base.get(a_played_col) or 0.0)
                b_games = float(base.get(b_played_col) or 0.0)
                a_map_elo = blend_map_elo(
                    a_wp,
                    dynamic_rating=base.get(a_dynamic_col),
                    dynamic_form=base.get(a_form_col),
                    games_played=a_games,
                )
                b_map_elo = blend_map_elo(
                    b_wp,
                    dynamic_rating=base.get(b_dynamic_col),
                    dynamic_form=base.get(b_form_col),
                    games_played=b_games,
                )
                rows.append(
                    {
                        **base,
                        "map_name": map_name,
                        "map_id": float(MAP_NAME_TO_ID[map_name]),
                        "team_a_map_win_pct": a_wp,
                        "team_b_map_win_pct": b_wp,
                        "map_win_pct_diff": diff,
                        "map_win_pct_ratio": ratio,
                        "team_a_map_games_played": a_games,
                        "team_b_map_games_played": b_games,
                        "team_a_map_elo": a_map_elo,
                        "team_b_map_elo": b_map_elo,
                        "map_elo_diff": a_map_elo - b_map_elo,
                    }
                )

        if not rows:
            return pl.DataFrame(
                schema={col: pl.Float64 for col in MAP_FEATURE_COLUMNS + ["label"]}
            )
        return pl.DataFrame(rows, strict=False)

    # ── Prediction ────────────────────────────────────────────────────────────

    def predict_series(
        self,
        map_feature_frame: pl.DataFrame,
        best_of: int = 3,
        market_implied_prob: float | None = None,
    ) -> dict[str, Any]:
        """Predict win probability for each map then aggregate into a series probability.

        Returns a dict with:
            map_predictions   – list of {map_name, probability, predicted_winner} per map
            series_probability – aggregated Bo{best_of} win probability for team_a
        """
        if map_feature_frame.is_empty():
            return {
                "map_predictions": [],
                "series_probability": 0.5,
                "scoreline_distribution": {},
                "predicted_scoreline": None,
                "predicted_scoreline_probability": None,
            }

        self.ensure_loaded()
        X = map_feature_frame.select(self.feature_columns).to_numpy()
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="X does not have valid feature names"
            )
            probs = self.calibrated_model.predict_proba(X)[:, 1]

        map_preds: list[dict[str, Any]] = []
        for i, prob in enumerate(probs):
            row = map_feature_frame.row(i, named=True)
            team_a = row.get("team_a")
            team_b = row.get("team_b")
            map_preds.append(
                {
                    "map_name": row.get("map_name", f"map_{i}"),
                    "probability": round(float(prob), 4),
                    "predicted_winner": team_a if prob >= 0.5 else team_b,
                }
            )

        series_prob = series_win_probability(
            [p["probability"] for p in map_preds], best_of
        )
        scoreline_distribution = series_scoreline_distribution(
            [p["probability"] for p in map_preds], best_of
        )
        predicted_scoreline: str | None = None
        predicted_scoreline_probability: float | None = None
        if scoreline_distribution:
            predicted_scoreline, predicted_scoreline_probability = max(
                scoreline_distribution.items(),
                key=lambda item: item[1],
            )
        return {
            "map_predictions": map_preds,
            "series_probability": series_prob,
            "scoreline_distribution": scoreline_distribution,
            "predicted_scoreline": predicted_scoreline,
            "predicted_scoreline_probability": predicted_scoreline_probability,
        }

    def ensure_loaded(self) -> None:
        if self.base_model is None or self.calibrated_model is None:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    "No trained map-level model found. Run `python main.py --retrain` first."
                )
            self.load()


# ── Module-level singletons and convenience functions ─────────────────────────

_MODEL = CS2BettingModel()
_MAP_MODEL = MapLevelModel()


def train_model(
    training_frame: pl.DataFrame | None = None,
    dataset_paths: list[str | Path] | None = None,
    lookback_days: int | None = None,
) -> dict[str, Any]:
    return _MODEL.train(
        training_frame=training_frame,
        dataset_paths=dataset_paths,
        lookback_days=lookback_days,
    )


def train_map_model(
    dataset_paths: list[str | Path] | None = None,
    lookback_days: int | None = None,
) -> dict[str, Any]:
    """Train the per-map model independently from the match-level model."""
    try:
        return _MAP_MODEL.train(
            dataset_paths=dataset_paths, lookback_days=lookback_days
        )
    except (FileNotFoundError, ValueError) as exc:
        LOGGER.warning("Map model training skipped: %s", exc)
        return {"status": "skipped", "reason": str(exc)}


def predict_matches(
    feature_input: pl.DataFrame | list[dict[str, Any]] | dict[str, Any],
    market_implied_probs: list[float] | None = None,
) -> list[PredictionResult]:
    return _MODEL.predict(
        feature_input=feature_input, market_implied_probs=market_implied_probs
    )


def predict_series(
    map_feature_frame: pl.DataFrame,
    best_of: int = 3,
    market_implied_prob: float | None = None,
) -> dict[str, Any]:
    """Predict per-map probabilities and aggregate into a series win probability."""
    try:
        return _MAP_MODEL.predict_series(
            map_feature_frame=map_feature_frame,
            best_of=best_of,
            market_implied_prob=market_implied_prob,
        )
    except FileNotFoundError:
        return {
            "map_predictions": [],
            "series_probability": None,
            "scoreline_distribution": {},
            "predicted_scoreline": None,
            "predicted_scoreline_probability": None,
        }


def load_model() -> CS2BettingModel:
    _MODEL.ensure_loaded()
    return _MODEL


def load_map_model() -> MapLevelModel:
    _MAP_MODEL.ensure_loaded()
    return _MAP_MODEL
