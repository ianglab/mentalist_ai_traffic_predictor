"""Shared paths, constants and metric definitions for the mentalist pipeline."""

from pathlib import Path

# mentalist/  (parent of src/config.py's src/ dir)
PROJECT_ROOT = Path(__file__).resolve().parents[1]

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# Per-UE metric names, matching xApps/python/threads_kpm_mon_xapp.py's default --metrics for
# KPM report styles 2/5.
UE_METRICS = [
    "DRB.RlcSduDelayDl",
    "DRB.UEThpDl",
    "DRB.UEThpUl",
    "DRB.RlcSduTransmittedVolumeDL",
    "DRB.RlcSduTransmittedVolumeUL",
    "DRB.AirIfDelayUl",
    "DRB.RlcDelayUl",
]
# DRB.RlcPacketDropRateDl was dropped: constant 0 across almost every row in
# this dataset, so it carries no information for a tree-based model to split on.

# IDLE is a learned class (sessions 30_idle_3/31_idle_3 supply real labeled
# idle traffic), not a hardcoded zero-throughput rule.
CLASSES = ["VOD", "OC", "CG", "IDLE"]

# Samples arrive ~1/second. 8s was chosen via a tuned grouped-CV search over
# candidate window sizes (excluding TEST_SESSIONS).
WINDOW_SECONDS = 8
STEP_SECONDS = 8

# Sessions held out entirely as the final test set. Picked explicitly, one
# pure session per class, rather than a random group split -- with only ~13
# sessions, a random split can easily drop a thin class (e.g. CG) from
# train or test entirely.
TEST_SESSIONS = [
    "9_natureza_VOD_4k_4",  # pure VOD
    "26_oc_4",  # pure OC
    "20_cs2_cg_2",  # pure CG
    "31_idle_3",  # pure IDLE
]

RANDOM_STATE = 42

# Redis wire format for mentalist's published predictions -- single source
# of truth for key/channel names.
MENTALIST_PREDICTIONS_SET_KEY = "mentalist:predictions:all"
MENTALIST_PREDICTION_KEY_FMT = "mentalist:prediction:{ue_id}"
# One set per CLASSES value, so a reader can SMEMBERS the class directly
# instead of scanning every live prediction.
MENTALIST_PREDICTIONS_CLASS_KEY_FMT = "mentalist:predictions:class:{predicted_class}"
MENTALIST_TTL_SECONDS = 5
MENTALIST_PREDICTIONS_CHANNEL = "mentalist:predictions:updates"
