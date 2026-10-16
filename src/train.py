"""CLI: build features from a labeled long-format dataset CSV, use Optuna to
search hyperparameters for DecisionTreeClassifier and RandomForestClassifier
under grouped cross-validation, refit each on the full training split, and
save every candidate (+ label encoder, feature list, metrics) to
mentalist/artifacts/. `metrics.json`'s `selected_model` is picked by
held-out TEST_SESSIONS accuracy, not the CV score -- with only ~13 sessions
total, a CV fold holds too few sessions for a reliable ranking signal.

Usage:
    python src/train.py [--csv mentalist_dataset.csv] [--n-trials 30] [--n-splits 4]
"""

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

try:
    from sklearn.model_selection import StratifiedGroupKFold

    _HAS_SGKF = True
except ImportError:  # sklearn < 1.1
    from sklearn.model_selection import GroupKFold

    _HAS_SGKF = False

from config import ARTIFACTS_DIR, CLASSES, PROJECT_ROOT, RANDOM_STATE, TEST_SESSIONS
from features import build_feature_windows

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _dt_param_space(trial: optuna.Trial) -> dict:
    return {
        "criterion": trial.suggest_categorical("criterion", ["gini", "entropy", "log_loss"]),
        "max_depth": trial.suggest_int("max_depth", 3, 25),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 40),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        "max_features": trial.suggest_categorical("max_features", [None, "sqrt", "log2"]),
    }


def _rf_param_space(trial: optuna.Trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=25),
        "max_depth": trial.suggest_int("max_depth", 3, 25),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 40),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
    }


@dataclass
class ModelSpec:
    """One candidate model family. `featurizer` is reserved for a model
    needing a different input than the shared flat feature_df; None (all of
    today's specs) means "use build_feature_windows() output as-is"."""

    name: str
    display_name: str
    model_cls: type
    param_space_fn: Callable
    fixed_kwargs: dict
    featurizer: Callable = None


# class_weight is fixed to "balanced" for both models rather than tuned --
# CG is consistently the thinnest class and should always be up-weighted.
MODEL_SPECS = {
    "decision_tree": ModelSpec(
        "decision_tree", "Decision Tree", DecisionTreeClassifier, _dt_param_space,
        {"class_weight": "balanced", "random_state": RANDOM_STATE},
    ),
    "random_forest": ModelSpec(
        "random_forest", "Random Forest", RandomForestClassifier, _rf_param_space,
        {"class_weight": "balanced", "random_state": RANDOM_STATE, "n_jobs": -1},
    ),
}


def _load_dataset(csv_path: Path) -> pd.DataFrame:
    """Loads the labeled long-format dataset: one row per
    (session_id, ue_id, timestamp), columns timestamp,session_id,ue_id,
    label,<UE_METRICS...>."""
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def _log_class_counts(long_df: pd.DataFrame) -> None:
    counts = (
        long_df.drop_duplicates(["session_id", "ue_id"])["label"]
        .value_counts()
        .to_dict()
    )
    logger.info("Labeled UE-sessions per class: %s", counts)


def _cv_scores(model_cls, model_kwargs, X, y, groups, n_splits=4, verbose=True):
    if _HAS_SGKF:
        splitter = StratifiedGroupKFold(
            n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE
        )
    else:
        splitter = GroupKFold(n_splits=n_splits)

    scores = []
    for fold, (train_idx, val_idx) in enumerate(splitter.split(X, y, groups)):
        model = model_cls(**model_kwargs)
        model.fit(X[train_idx], y[train_idx])
        preds = model.predict(X[val_idx])
        score = f1_score(y[val_idx], preds, average="macro")
        scores.append(score)
        if verbose:
            logger.info("  fold %d macro-F1: %.3f", fold, score)
    return scores


def _tune_model(model_cls, param_space_fn, fixed_kwargs, X, y, groups, n_trials, n_splits):
    def objective(trial):
        params = {**param_space_fn(trial), **fixed_kwargs}
        scores = _cv_scores(model_cls, params, X, y, groups, n_splits=n_splits, verbose=False)
        return float(np.mean(scores))

    def log_progress(study, trial):
        if (trial.number + 1) % 10 == 0 or trial.number == 0:
            logger.info(
                "  trial %d/%d: score=%.3f best=%.3f",
                trial.number + 1,
                n_trials,
                trial.value,
                study.best_value,
            )

    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials, callbacks=[log_progress])
    return study


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv", type=str, default=str(PROJECT_ROOT / "mentalist_dataset.csv"),
        help="Path to the labeled long-format dataset CSV",
    )
    parser.add_argument(
        "--n-trials", type=int, default=30, help="Optuna trials per candidate model"
    )
    parser.add_argument(
        "--n-splits", type=int, default=4, help="Grouped CV folds used as the tuning objective"
    )
    return parser.parse_args()


def main():
    args = _parse_args()

    long_df = _load_dataset(Path(args.csv))
    _log_class_counts(long_df)

    feature_df, feature_cols = build_feature_windows(long_df)
    logger.info(
        "Built %d feature windows across %d sessions",
        len(feature_df),
        feature_df["session_id"].nunique(),
    )

    label_encoder = LabelEncoder()
    y_all = label_encoder.fit_transform(feature_df["label"])
    X_all = feature_df[feature_cols].to_numpy()
    groups_all = feature_df["session_id"].to_numpy()

    # Hold out whole sessions (never mix a session's windows across
    # train/test), using the explicit config.TEST_SESSIONS list rather than
    # a random group split, which can drop a whole class.
    missing_test_sessions = set(TEST_SESSIONS) - set(groups_all)
    if missing_test_sessions:
        raise RuntimeError(
            f"config.TEST_SESSIONS references session(s) not present in the "
            f"loaded data: {missing_test_sessions}"
        )
    test_mask = pd.Series(groups_all).isin(TEST_SESSIONS).to_numpy()
    train_idx, test_idx = (~test_mask).nonzero()[0], test_mask.nonzero()[0]

    X_train, y_train, groups_train = (
        X_all[train_idx],
        y_all[train_idx],
        groups_all[train_idx],
    )
    X_test, y_test = X_all[test_idx], y_all[test_idx]
    test_sessions = sorted(set(groups_all[test_idx]))
    logger.info("Held-out test sessions: %s", test_sessions)

    test_label_counts = (
        pd.Series(label_encoder.inverse_transform(y_all[test_idx])).value_counts().to_dict()
    )
    logger.info("Held-out test set class distribution (feature windows): %s", test_label_counts)
    missing = set(CLASSES) - set(test_label_counts)
    if missing:
        logger.warning(
            "Test sessions have no examples of class(es) %s -- consider changing "
            "TEST_SESSIONS in config.py",
            missing,
        )

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(label_encoder, ARTIFACTS_DIR / "label_encoder.joblib")
    joblib.dump(feature_cols, ARTIFACTS_DIR / "feature_cols.joblib")
    joblib.dump(test_sessions, ARTIFACTS_DIR / "test_sessions.joblib")

    # Every candidate is tuned, refit, and persisted -- not just the
    # CV-winner -- so they can be compared side-by-side (see evaluate.py).
    results = {}
    for name, spec in MODEL_SPECS.items():
        logger.info("Tuning %s with Optuna (%d trials, %d-fold CV) ...", name, args.n_trials, args.n_splits)
        study = _tune_model(
            spec.model_cls, spec.param_space_fn, spec.fixed_kwargs, X_train, y_train, groups_train,
            n_trials=args.n_trials, n_splits=args.n_splits,
        )
        best_params = {**spec.fixed_kwargs, **study.best_params}
        logger.info("%s best CV macro-F1: %.3f (params: %s)", name, study.best_value, study.best_params)

        final_model = spec.model_cls(**best_params)
        final_model.fit(X_train, y_train)
        model_dir = ARTIFACTS_DIR / name
        model_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(final_model, model_dir / "model.joblib")

        # cv_macro_f1_mean only tunes hyperparameters -- selected_model below
        # uses the held-out TEST_SESSIONS score instead, since a CV fold here
        # holds too few sessions for a reliable ranking signal.
        test_preds = final_model.predict(X_test)
        test_accuracy = float(np.mean(test_preds == y_test))
        test_macro_f1 = float(f1_score(y_test, test_preds, average="macro"))
        logger.info("%s held-out test accuracy: %.3f (macro-F1: %.3f)", name, test_accuracy, test_macro_f1)

        results[name] = {
            "cv_macro_f1_mean": float(study.best_value),
            "test_accuracy": test_accuracy,
            "test_macro_f1": test_macro_f1,
            "best_params": study.best_params,
        }

    best_name = max(results, key=lambda n: results[n]["test_accuracy"])
    logger.info("Best held-out test accuracy overall: %s (used as the default at inference time)", best_name)

    metrics = {
        "selected_model": best_name,
        "cv_results": results,
        "n_trials": args.n_trials,
        "n_splits": args.n_splits,
        "test_sessions": test_sessions,
        "test_class_distribution": test_label_counts,
    }
    with open(ARTIFACTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Saved every model in %s to its own artifacts/<name>/ subdirectory", list(MODEL_SPECS))
    logger.info("Run `python src/evaluate.py` to score all of them on the held-out test sessions.")


if __name__ == "__main__":
    main()
