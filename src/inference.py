"""Framework-agnostic prediction interface for the trained mentalist model.

No dependency on E2/RMR/Redis -- just turns a short window of raw KPM
samples for one UE into a (label, probabilities) prediction.
"""

import functools
import json
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch

from cnn_models import CNN_MODEL_SPECS
from config import ARTIFACTS_DIR, CLASSES, UE_METRICS
from features import metric_columns, window_features
from sequence_features import apply_minmax


def _default_model_name() -> str:
    """Reads the best-scoring model from the last train.py run, so a
    retrain that picks a new winner needs no code change here."""
    try:
        with open(ARTIFACTS_DIR / "metrics.json") as f:
            return json.load(f)["selected_model"]
    except (FileNotFoundError, KeyError):
        return "decision_tree"


DEFAULT_MODEL_NAME = _default_model_name()


@functools.lru_cache(maxsize=8)
def load_artifacts(model_name: str = DEFAULT_MODEL_NAME):
    """Loads one tabular model (artifacts/<model_name>/model.joblib) plus
    the shared label encoder/feature column list saved by train.py."""
    model = joblib.load(ARTIFACTS_DIR / model_name / "model.joblib")
    label_encoder = joblib.load(ARTIFACTS_DIR / "label_encoder.joblib")
    feature_cols = joblib.load(ARTIFACTS_DIR / "feature_cols.joblib")
    return model, label_encoder, feature_cols


@functools.lru_cache(maxsize=8)
def _load_cnn_artifacts(model_name: str):
    """CNN counterpart to load_artifacts() -- a CNN's on-disk layout
    (model.pt/config.json/normalization.json) doesn't match the tabular
    models'. Only called for CNN_MODEL_SPECS names."""
    model_dir = ARTIFACTS_DIR / model_name
    with open(model_dir / "config.json") as f:
        cfg = json.load(f)
    model_cls, _, output_kind = CNN_MODEL_SPECS[model_name]
    model = model_cls(cfg["num_feats"], cfg["window_seconds"], len(cfg["classes"]))
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True))
    model.eval()
    with open(model_dir / "normalization.json") as f:
        norm_params = json.load(f)
    return model, output_kind, norm_params


def _predict_cnn(samples: List[dict], model_name: str) -> Tuple[str, Dict[str, float]]:
    """CNN counterpart to the tabular branch of predict_from_samples().
    Unlike the tabular path, the window length must exactly match the
    model's trained window_seconds (its layers are sized for that shape at
    construction time) -- see artifacts/<name>/config.json.
    """
    model, output_kind, norm_params = _load_cnn_artifacts(model_name)

    window_df = pd.DataFrame(samples).reindex(columns=UE_METRICS)
    arr = np.nan_to_num(window_df.to_numpy(dtype=np.float32), nan=0.0)
    X = apply_minmax(arr[np.newaxis, :, :], norm_params)

    with torch.no_grad():
        out = model(torch.from_numpy(X).unsqueeze(1))
        logits = out[1] if output_kind == "feature_logits" else out
        proba = out.exp()[0] if output_kind == "log_softmax" else torch.softmax(logits, dim=1)[0]
        pred_idx = int(logits.argmax(dim=1)[0])

    label = CLASSES[pred_idx]
    proba_map = {cls: float(p) for cls, p in zip(CLASSES, proba.tolist())}
    return label, proba_map


def predict_from_samples(
    samples: List[dict], model_name: str = DEFAULT_MODEL_NAME
) -> Tuple[str, Dict[str, float]]:
    """samples: per-second measurement dicts for one UE, keyed by UE_METRICS.
    Should match config.WINDOW_SECONDS in length (any window of >=2 samples
    works for tabular models; a CNN model_name needs an exact match, see
    _predict_cnn). model_name is one of MODEL_SPECS' or CNN_MODEL_SPECS' keys.

    Returns (predicted_label, {label: probability}).
    """
    if model_name in CNN_MODEL_SPECS:
        return _predict_cnn(samples, model_name)

    model, label_encoder, feature_cols = load_artifacts(model_name)

    window_df = pd.DataFrame(samples)
    feats = window_features(window_df, metric_columns())
    # feats.get(col, 0.0) only covers a missing key -- a metric absent from
    # every sample still comes back NaN, so fill that explicitly too.
    raw = [feats.get(col, 0.0) for col in feature_cols]
    row = np.array([[0.0 if pd.isna(v) else v for v in raw]])

    pred_idx = model.predict(row)[0]
    label = label_encoder.inverse_transform([pred_idx])[0]

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(row)[0]
        proba_map = {cls: float(p) for cls, p in zip(label_encoder.classes_, proba)}
    else:
        proba_map = {label: 1.0}

    return label, proba_map
