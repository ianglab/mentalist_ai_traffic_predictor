"""CLI: score every trained CNN baseline (cnn_models.CNN_MODEL_SPECS) on its
held-out test sessions, writing a confusion matrix and an accuracy-vs-epoch
plot per model -- the CNN-side counterpart to evaluate.py's per-model plots
for the tabular (Decision Tree/Random Forest) models.

Usage:
    python src/evaluate_cnn.py [--csv mentalist_dataset.csv]
"""

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from cnn_models import CNN_MODEL_SPECS
from config import ARTIFACTS_DIR, CLASSES, PROJECT_ROOT, TEST_SESSIONS
from sequence_features import apply_minmax, build_sequence_windows
from train import _load_dataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=str, default=str(PROJECT_ROOT / "mentalist_dataset.csv"))
    return parser.parse_args()


def _load_model(name: str, model_dir: Path):
    with open(model_dir / "config.json") as f:
        cfg = json.load(f)
    model_cls, display_name, output_kind = CNN_MODEL_SPECS[name]
    model = model_cls(cfg["num_feats"], cfg["window_seconds"], len(cfg["classes"]))
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    with open(model_dir / "normalization.json") as f:
        norm_params = json.load(f)
    return model, cfg, norm_params, display_name, output_kind


def _predict(model, X, output_kind):
    with torch.no_grad():
        xt = torch.from_numpy(X).unsqueeze(1)
        out = model(xt)
        logits = out[1] if output_kind == "feature_logits" else out
        return logits.argmax(dim=1).numpy()


def _plot_accuracy_epochs(history, display_name, out_path):
    epochs = [h["epoch"] + 1 for h in history]
    plt.figure(figsize=(7, 5))
    plt.plot(epochs, [h["train_accuracy"] for h in history], label="train accuracy")
    plt.plot(epochs, [h["val_accuracy"] for h in history], label="val accuracy")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.title(f"{display_name} -- accuracy per epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main():
    args = _parse_args()
    long_df = _load_dataset(Path(args.csv))

    for name in CNN_MODEL_SPECS:
        model_dir = ARTIFACTS_DIR / name
        if not (model_dir / "model.pt").exists():
            logger.warning("Skipping %s: no artifacts at %s (run train_cnn.py first)", name, model_dir)
            continue

        model, cfg, norm_params, display_name, output_kind = _load_model(name, model_dir)
        X, y, groups, _ = build_sequence_windows(
            long_df, window_seconds=cfg["window_seconds"], step_seconds=cfg["window_seconds"]
        )
        test_mask = np.isin(groups, TEST_SESSIONS)
        X_test, y_test = X[test_mask], y[test_mask]
        if len(X_test) == 0:
            raise RuntimeError(f"No sequence windows found for test sessions {TEST_SESSIONS}")
        X_test = apply_minmax(X_test, norm_params)

        y_true = np.array([CLASS_TO_IDX[c] for c in y_test])
        y_pred = _predict(model, X_test, output_kind)

        print(f"\n=== {display_name} ===")
        print(classification_report(y_true, y_pred, target_names=CLASSES, digits=3))

        cm = confusion_matrix(y_true, y_pred)
        ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(cmap="Blues")
        plt.title(f"{display_name} Test")
        plt.tight_layout()
        cm_path = model_dir / "confusion_matrix.png"
        plt.savefig(cm_path)
        plt.close()
        logger.info("Saved %s confusion matrix to %s", display_name, cm_path)

        with open(model_dir / "history.json") as f:
            history = json.load(f)
        acc_path = model_dir / "accuracy_epochs.png"
        _plot_accuracy_epochs(history, display_name, acc_path)
        logger.info("Saved %s accuracy-vs-epoch plot to %s", display_name, acc_path)


if __name__ == "__main__":
    main()
