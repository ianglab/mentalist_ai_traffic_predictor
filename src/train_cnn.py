"""CLI: train the CNN baselines (cnn_models.CNN_MODEL_SPECS) on the same
labeled long-format dataset CSV train.py uses, holding out the same
config.TEST_SESSIONS for a fair comparison against the tabular models.

Usage:
    python src/train_cnn.py [--models forwconv,resconv,tractor_cnn]
        [--csv mentalist_dataset.csv] [--window-seconds 8]
        [--epochs 60] [--patience 15] [--batch-size 64]
"""

import argparse
import json
import logging
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

from cnn_models import CNN_MODEL_SPECS
from config import ARTIFACTS_DIR, CLASSES, PROJECT_ROOT, RANDOM_STATE, TEST_SESSIONS, UE_METRICS
from sequence_features import apply_minmax, build_sequence_windows, fit_minmax
from train import _load_dataset  # reuse train.py's CSV loader, single source of truth

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=str, default=str(PROJECT_ROOT / "mentalist_dataset.csv"))
    parser.add_argument("--models", type=str, default=",".join(CNN_MODEL_SPECS),
                         help="Comma-separated subset of: " + ", ".join(CNN_MODEL_SPECS))
    parser.add_argument("--window-seconds", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=60,
                         help="Max epochs (a practical baseline budget, not the reference papers' 350)")
    parser.add_argument("--patience", type=int, default=15,
                         help="Early-stopping patience (epochs without val-loss improvement)")
    parser.add_argument("--lr-patience", type=int, default=5,
                         help="ReduceLROnPlateau patience before halving the learning rate")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--val-fraction", type=float, default=0.2,
                         help="Fraction of non-test sessions held out for validation (grouped, not random-row)")
    return parser.parse_args()


def _train_val_split(y: np.ndarray, groups: np.ndarray, val_fraction: float):
    """Grouped train/val split that keeps every class in the training side
    -- a class living in a single session (e.g. IDLE's 30_idle_3) could
    otherwise land wholly in validation. Reseeds until it does."""
    needed = set(y)
    for offset in range(100):
        splitter = GroupShuffleSplit(
            n_splits=1, test_size=val_fraction, random_state=RANDOM_STATE + offset
        )
        train_idx, val_idx = next(splitter.split(np.zeros(len(groups)), groups=groups))
        if set(y[train_idx]) == needed:
            return train_idx, val_idx
    raise RuntimeError("no grouped train/val split keeps every class in the training set")


def _run_epoch(model, loader, output_kind, criterion, optimizer=None):
    """optimizer given -> training mode + backprop; None -> eval mode, no grad.

    Returns (loss, accuracy, acc_per_class), acc_per_class a {class_name:
    accuracy} dict (i.e. per-class recall -- correct / support for that
    true class), persisted into history.json per epoch.
    """
    is_train = optimizer is not None
    model.train(is_train)
    total_loss, correct, n = 0.0, 0, 0
    class_correct = {c: 0 for c in CLASSES}
    class_total = {c: 0 for c in CLASSES}
    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for xb, yb in loader:
            if is_train:
                optimizer.zero_grad()
            out = model(xb)
            logits = out[1] if output_kind == "feature_logits" else out
            loss = criterion(logits, yb)
            if is_train:
                loss.backward()
                optimizer.step()
            preds = logits.argmax(dim=1)
            total_loss += loss.item() * xb.size(0)
            correct += (preds == yb).sum().item()
            n += xb.size(0)
            for idx, c in enumerate(CLASSES):
                mask = yb == idx
                class_total[c] += int(mask.sum().item())
                class_correct[c] += int((preds[mask] == idx).sum().item())
    acc_per_class = {
        c: (class_correct[c] / class_total[c] if class_total[c] else None) for c in CLASSES
    }
    return total_loss / n, correct / n, acc_per_class


def train_one_model(name: str, X_train, y_train, groups_train, X_test, y_test, args):
    model_cls, display_name, output_kind = CNN_MODEL_SPECS[name]
    logger.info("=== Training %s (%s) ===", display_name, name)

    train_idx, val_idx = _train_val_split(y_train, groups_train, args.val_fraction)
    X_tr, y_tr = X_train[train_idx], y_train[train_idx]
    X_val, y_val = X_train[val_idx], y_train[val_idx]

    norm_params = fit_minmax(X_tr)
    X_tr = apply_minmax(X_tr, norm_params)
    X_val = apply_minmax(X_val, norm_params)
    X_test_n = apply_minmax(X_test, norm_params)

    # Seeds the DataLoader shuffle and weight init for reproducibility.
    torch.manual_seed(RANDOM_STATE)

    def to_loader(X, y, shuffle):
        X_t = torch.from_numpy(X).unsqueeze(1)  # [n, 1, window_seconds, num_feats]
        y_t = torch.from_numpy(np.array([CLASS_TO_IDX[c] for c in y], dtype=np.int64))
        return DataLoader(TensorDataset(X_t, y_t), batch_size=args.batch_size, shuffle=shuffle)

    train_loader = to_loader(X_tr, y_tr, shuffle=True)
    val_loader = to_loader(X_val, y_val, shuffle=False)
    test_loader = to_loader(X_test_n, y_test, shuffle=False)

    model = model_cls(len(UE_METRICS), args.window_seconds, len(CLASSES))
    # class_weight="balanced"-equivalent, fit on the training split only.
    # Without it every CNN baseline collapses to ignoring CG (0 recall),
    # the thinnest class, despite it having plenty of windows overall.
    counts = Counter(y_tr)
    weights = torch.tensor(
        [len(y_tr) / (len(CLASSES) * counts.get(c, 1)) for c in CLASSES], dtype=torch.float32
    )
    criterion = nn.NLLLoss(weight=weights) if output_kind == "log_softmax" else nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.1, patience=args.lr_patience, min_lr=1e-5)

    history = []
    best_val_acc = -1.0
    best_val_loss_at_best_acc = None
    best_state = None
    epochs_without_improvement = 0

    for epoch in range(args.epochs):
        t0 = time.time()
        train_loss, train_acc, train_acc_per_class = _run_epoch(model, train_loader, output_kind, criterion, optimizer)
        val_loss, val_acc, val_acc_per_class = _run_epoch(model, val_loader, output_kind, criterion, optimizer=None)
        scheduler.step(val_loss)
        elapsed = time.time() - t0

        history.append({
            "epoch": epoch,
            "train_loss": train_loss, "train_accuracy": train_acc,
            "train_accuracy_per_class": train_acc_per_class,
            "val_loss": val_loss, "val_accuracy": val_acc,
            "val_accuracy_per_class": val_acc_per_class,
            "lr": optimizer.param_groups[0]["lr"], "epoch_seconds": elapsed,
        })
        logger.info(
            "%s epoch %3d/%d: train_loss=%.4f train_acc=%.3f val_loss=%.4f val_acc=%.3f lr=%.1e",
            display_name, epoch + 1, args.epochs, train_loss, train_acc, val_loss, val_acc,
            optimizer.param_groups[0]["lr"],
        )

        # Checkpoint on val accuracy, not val loss: under class weighting
        # loss can bottom out early while accuracy keeps climbing.
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss_at_best_acc = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement > args.patience:
                logger.info("%s: early stopping at epoch %d (no val-accuracy improvement for %d epochs)",
                            display_name, epoch + 1, args.patience)
                break

    model.load_state_dict(best_state)
    test_loss, test_acc, test_acc_per_class = _run_epoch(model, test_loader, output_kind, criterion, optimizer=None)
    logger.info("%s: held-out test accuracy %.3f (best val_accuracy=%.3f)", display_name, test_acc, best_val_acc)

    model_dir = ARTIFACTS_DIR / name
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_dir / "model.pt")
    with open(model_dir / "normalization.json", "w") as f:
        json.dump(norm_params, f, indent=2)
    with open(model_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    config = {
        "architecture": name,
        "display_name": display_name,
        "output_kind": output_kind,
        "window_seconds": args.window_seconds,
        "num_feats": len(UE_METRICS),
        "metric_order": UE_METRICS,
        "classes": CLASSES,
        "best_val_accuracy": best_val_acc,
        "best_val_loss": best_val_loss_at_best_acc,
        "test_accuracy": test_acc,
        "test_accuracy_per_class": test_acc_per_class,
        "epochs_trained": len(history),
    }
    with open(model_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    logger.info("Saved %s artifacts to %s", display_name, model_dir)
    return config


def main():
    args = _parse_args()
    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    for name in model_names:
        if name not in CNN_MODEL_SPECS:
            raise SystemExit(f"Unknown model {name!r}, expected one of {list(CNN_MODEL_SPECS)}")

    long_df = _load_dataset(Path(args.csv))
    X, y, groups, _ = build_sequence_windows(long_df, window_seconds=args.window_seconds, step_seconds=args.window_seconds)
    logger.info("Built %d sequence windows (window_seconds=%d) across %d sessions",
                len(X), args.window_seconds, len(set(groups)))

    test_mask = np.isin(groups, TEST_SESSIONS)
    X_train, y_train, groups_train = X[~test_mask], y[~test_mask], groups[~test_mask]
    X_test, y_test = X[test_mask], y[test_mask]
    logger.info("Train/val pool: %d windows across %d sessions; held-out test: %d windows",
                len(X_train), len(set(groups_train)), len(X_test))

    all_results = {}
    for name in model_names:
        all_results[name] = train_one_model(name, X_train, y_train, groups_train, X_test, y_test, args)

    print("\nmodel        test_accuracy  best_val_accuracy  epochs_trained")
    for name, cfg in all_results.items():
        print(f"{name:<12} {cfg['test_accuracy']:.3f}          {cfg['best_val_accuracy']:.3f}              {cfg['epochs_trained']}")
    logger.info("Run `python src/evaluate_cnn.py` for confusion matrices and accuracy-vs-epoch plots.")


if __name__ == "__main__":
    main()
