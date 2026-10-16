"""Raw per-timestep sequence windows, for the CNN baselines in
cnn_models.py/train_cnn.py -- the sibling of features.py's
build_feature_windows(), which instead flattens each window into
mean/std/min/max/delta stats for the tabular models.
"""

import numpy as np
import pandas as pd

from config import STEP_SECONDS, UE_METRICS, WINDOW_SECONDS


def build_sequence_windows(
    df: pd.DataFrame,
    window_seconds: int = WINDOW_SECONDS,
    step_seconds: int = STEP_SECONDS,
):
    """Returns (X, y, groups, window_meta).

    X: float32 array [n_windows, window_seconds, len(UE_METRICS)], missing
    values filled with 0.0 (same convention as build_feature_windows).
    y: string label per window. groups: session_id per window. window_meta:
    a DataFrame with session_id/ue_id/window_start, row-aligned with X/y/groups.

    Windows are tumbling and never cross a (session_id, ue_id) boundary --
    same windowing semantics as the tabular path, without the summary stats.
    """
    if step_seconds != window_seconds:
        raise NotImplementedError(
            "Overlapping windows (step_seconds != window_seconds) aren't "
            "implemented yet -- keep them equal or extend this function."
        )

    windows, labels, groups, meta_rows = [], [], [], []
    for (session_id, ue_id), group in df.groupby(["session_id", "ue_id"], sort=False):
        group = group.sort_values("timestamp").reset_index(drop=True)
        label = group["label"].iloc[0]
        n_windows = len(group) // window_seconds
        for w in range(n_windows):
            start = w * window_seconds
            end = start + window_seconds
            window_df = group.iloc[start:end]
            arr = window_df[UE_METRICS].to_numpy(dtype=np.float32)
            arr = np.nan_to_num(arr, nan=0.0)
            windows.append(arr)
            labels.append(label)
            groups.append(session_id)
            meta_rows.append(
                {
                    "session_id": session_id,
                    "ue_id": ue_id,
                    "window_start": window_df["timestamp"].iloc[0],
                }
            )

    X = np.stack(windows, axis=0) if windows else np.empty((0, window_seconds, len(UE_METRICS)), dtype=np.float32)
    y = np.array(labels, dtype=object)
    groups = np.array(groups, dtype=object)
    window_meta = pd.DataFrame(meta_rows)
    return X, y, groups, window_meta


def fit_minmax(X_train: np.ndarray) -> dict:
    """Per-metric (last-axis) min/max fit on the training split only.
    Returns {"min": [...], "max": [...]} (one entry per metric, config.UE_METRICS order)."""
    flat = X_train.reshape(-1, X_train.shape[-1])
    return {"min": flat.min(axis=0).tolist(), "max": flat.max(axis=0).tolist()}


def apply_minmax(X: np.ndarray, params: dict) -> np.ndarray:
    """Applies a fit_minmax() transform, scaling to [0, 1]. A metric with
    zero training-time variance (max == min) is set to 0 -- it carries no
    information anyway, and would otherwise divide by zero."""
    lo = np.array(params["min"], dtype=np.float32)
    hi = np.array(params["max"], dtype=np.float32)
    span = hi - lo
    safe_span = np.where(span == 0, 1.0, span)
    out = (X - lo) / safe_span
    out[..., span == 0] = 0.0
    return np.clip(out, 0.0, 1.0).astype(np.float32)
