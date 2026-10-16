"""CLI: score the model saved by train.py on its held-out test sessions.

Usage:
    python src/evaluate.py [--csv mentalist_dataset.csv]
"""

import argparse
import logging
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from config import ARTIFACTS_DIR, PROJECT_ROOT
from features import build_feature_windows
from inference import load_artifacts
from train import MODEL_SPECS

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def _load_dataset(csv_path: Path) -> pd.DataFrame:
    """Loads the labeled long-format dataset from CSV: one row per
    (session_id, ue_id, timestamp), columns timestamp,session_id,ue_id,
    label,<UE_METRICS...> -- see mentalist_dataset.csv's header."""
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv", type=str, default=str(PROJECT_ROOT / "mentalist_dataset.csv"),
        help="Path to the labeled long-format dataset CSV",
    )
    return parser.parse_args()


def _evaluate_one(name, spec, test_df, feature_cols, label_encoder):
    model, _, _ = load_artifacts(name)
    X_test = test_df[feature_cols].to_numpy()
    y_test = label_encoder.transform(test_df["label"])
    preds = model.predict(X_test)

    print(f"\n=== {spec.display_name} ===")
    print(
        classification_report(y_test, preds, target_names=label_encoder.classes_, digits=3)
    )

    model_dir = ARTIFACTS_DIR / name
    model_dir.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_test, preds)
    ConfusionMatrixDisplay(cm, display_labels=label_encoder.classes_).plot(cmap="Blues")
    plt.title(f"{spec.display_name} Test")
    plt.tight_layout()
    cm_path = model_dir / "confusion_matrix.png"
    plt.savefig(cm_path)
    plt.close()
    logger.info("Saved %s confusion matrix to %s", spec.display_name, cm_path)

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        order = np.argsort(importances)[::-1][:20]
        plt.figure(figsize=(8, 6))
        plt.barh([feature_cols[i] for i in order][::-1], importances[order][::-1])
        plt.title(f"{spec.display_name} -- Top 20 feature importances")
        plt.tight_layout()
        fi_path = model_dir / "feature_importances.png"
        plt.savefig(fi_path)
        plt.close()
        logger.info("Saved %s feature importances to %s", spec.display_name, fi_path)
    else:
        logger.info("%s has no feature_importances_; skipping importance plot", spec.display_name)


def main():
    args = _parse_args()

    _, label_encoder, feature_cols = load_artifacts()
    test_sessions = joblib.load(ARTIFACTS_DIR / "test_sessions.joblib")

    long_df = _load_dataset(Path(args.csv))
    feature_df, _ = build_feature_windows(long_df)
    test_df = feature_df[feature_df["session_id"].isin(test_sessions)]
    if test_df.empty:
        raise RuntimeError(f"No feature windows found for test sessions {test_sessions}")

    logger.info("Held-out test sessions: %s (%d windows)", test_sessions, len(test_df))

    for name, spec in MODEL_SPECS.items():
        _evaluate_one(name, spec, test_df, feature_cols, label_encoder)


if __name__ == "__main__":
    main()
