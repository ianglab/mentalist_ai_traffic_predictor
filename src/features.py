"""Turns the long per-second (session_id, ue_id, timestamp) DataFrame loaded
from the dataset CSV into a tabular feature matrix: fixed-size,
non-overlapping windows per UE, with mean/std/min/max/delta per metric.
`delta` (last - first valid sample) captures short-term trend that a single
snapshot would miss.
"""

import pandas as pd

from config import STEP_SECONDS, UE_METRICS, WINDOW_SECONDS


def metric_columns():
    return UE_METRICS


def window_features(window_df: pd.DataFrame, metric_cols: list) -> dict:
    feats = {}
    for col in metric_cols:
        # At real-time inference, a metric absent from every sample in the
        # window means the column itself is missing (not just NaN-filled) --
        # treat that the same as an all-NaN column instead of a KeyError.
        series = window_df[col] if col in window_df.columns else pd.Series(dtype=float)
        feats[f"{col}_mean"] = series.mean()
        feats[f"{col}_std"] = series.std()
        feats[f"{col}_min"] = series.min()
        feats[f"{col}_max"] = series.max()
        valid = series.dropna()
        feats[f"{col}_delta"] = (
            valid.iloc[-1] - valid.iloc[0] if len(valid) >= 2 else 0.0
        )
    return feats


def build_feature_windows(
    df: pd.DataFrame,
    window_seconds: int = WINDOW_SECONDS,
    step_seconds: int = STEP_SECONDS,
):
    """Returns (feature_df, feature_cols). feature_df has one row per
    (session_id, ue_id, window), the engineered feature columns, plus
    session_id/ue_id/label/window_start. A metric never reported for a whole
    window is filled with 0 after aggregation (absent counter == no activity).
    """
    if step_seconds != window_seconds:
        raise NotImplementedError(
            "Overlapping windows (step_seconds != window_seconds) aren't "
            "implemented yet -- keep them equal or extend this function."
        )

    metric_cols = metric_columns()
    rows = []
    for (session_id, ue_id), group in df.groupby(
        ["session_id", "ue_id"], sort=False
    ):
        group = group.sort_values("timestamp").reset_index(drop=True)
        label = group["label"].iloc[0]
        n_windows = len(group) // window_seconds
        for w in range(n_windows):
            start = w * window_seconds
            end = start + window_seconds
            window_df = group.iloc[start:end]
            feats = window_features(window_df, metric_cols)
            feats.update(
                {
                    "session_id": session_id,
                    "ue_id": ue_id,
                    "label": label,
                    "window_start": window_df["timestamp"].iloc[0],
                }
            )
            rows.append(feats)

    feature_df = pd.DataFrame(rows)
    feature_cols = [f"{col}_{stat}" for col in metric_cols for stat in ("mean", "std", "min", "max", "delta")]
    feature_df[feature_cols] = feature_df[feature_cols].fillna(0.0)
    return feature_df, feature_cols
