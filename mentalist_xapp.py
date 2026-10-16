#!/usr/bin/env python3
"""Real-time traffic-classifier xApp built on top of mentalist/src/inference.py.

Does not subscribe to E2 directly: it reads UE-level KPM samples another
xApp (kpm_mon_mentalist_provider_xapp.py, or kpm_mon_multiple_cell_xapp.py)
already publishes to the shared dbaas Redis, via the "kpm:users:updates"
pub/sub channel and "kpm:user:<...>" hashes, keeps a short rolling per-UE
sample buffer, and publishes a predicted traffic class (VOD/OC/CG/IDLE) +
confidence back into dbaas.

Must be run inside the shared python_xapp_runner container alongside that
producer xApp (see README.md's "Running it"), not as a standalone deployment.
"""
import argparse
import json
import os
import signal
import sys
import threading
import time
from collections import deque
from datetime import datetime

import pandas as pd
import redis

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from config import (  # noqa: E402
    MENTALIST_PREDICTION_KEY_FMT,
    MENTALIST_PREDICTIONS_CHANNEL,
    MENTALIST_PREDICTIONS_CLASS_KEY_FMT,
    MENTALIST_PREDICTIONS_SET_KEY,
    MENTALIST_TTL_SECONDS,
    UE_METRICS,
    WINDOW_SECONDS,
)
from features import window_features  # noqa: E402
from inference import DEFAULT_MODEL_NAME, predict_from_samples  # noqa: E402

# Which trained model to run (decision_tree/random_forest/forwconv/resconv/
# tractor_cnn). --model overrides this; unset falls back to
# artifacts/metrics.json's selected_model.
MENTALIST_MODEL = os.environ.get("MENTALIST_MODEL", DEFAULT_MODEL_NAME)

DBAAS_HOST = os.environ.get("DBAAS_HOST", "dbaas")
DBAAS_PORT = int(os.environ.get("DBAAS_PORT", "6379"))

# Published by kpm_mon_multiple_cell_xapp.py's _publish_user_state; duplicated
# here since that module isn't meant to be imported as a library.
KPM_USERS_CHANNEL = "kpm:users:updates"

# Rate-gate: once a UE's window is full, re-run inference at most this often.
PREDICTION_INTERVAL_SECONDS = 8

# Once the floor above allows a re-prediction, only actually re-run the model
# if a metric's mean moved by more than PREDICTION_STD_Z_THRESHOLD std devs
# since the last real prediction (PREDICTION_STD_FLOOR guards near-zero-std
# metrics from tripping on noise). PREDICTION_MAX_INTERVAL_SECONDS forces a
# re-validation regardless, so a UE can't get stuck on a stale label forever.
PREDICTION_MAX_INTERVAL_SECONDS = 60
PREDICTION_STD_Z_THRESHOLD = 1.0
PREDICTION_STD_FLOOR = 1e-6

# Reconnect-with-backoff pacing for the kpm:users:updates subscriber loop.
SUBSCRIBER_BACKOFF_INITIAL_S = 1.0
SUBSCRIBER_BACKOFF_MAX_S = 30.0
SUBSCRIBER_POLL_TIMEOUT_S = 1.0


class MentalistXapp:
    def __init__(self, model_name=MENTALIST_MODEL):
        self.model_name = model_name
        self.r = redis.Redis(host=DBAAS_HOST, port=DBAAS_PORT, decode_responses=True)
        # ue_id -> deque of per-second sample dicts. Keyed by the raw UE id
        # (e2_node_id prefix stripped in _on_kpm_user_update) -- safe only
        # because the provider xApp is pinned to one --e2_node_id; revisit
        # if multi-node support returns (two DUs could collide on the same id).
        self._buffers = {}
        # ue_id -> (monotonic_ts_of_last_prediction, label, proba, feature_means).
        self._last_prediction = {}
        self._buffers_lock = threading.Lock()
        self._shutdown = threading.Event()

    def should_predict(self, ue_id: str, buffer: deque) -> bool:
        """Time floor: window must be full, and at least
        PREDICTION_INTERVAL_SECONDS must have passed since the last real
        prediction. Must be called while holding self._buffers_lock.
        A floor, not the whole decision -- see _should_recompute.
        """
        if len(buffer) < buffer.maxlen:
            return False
        cached = self._last_prediction.get(ue_id)
        return cached is None or (time.monotonic() - cached[0]) >= PREDICTION_INTERVAL_SECONDS

    def _should_recompute(self, cached, stats: dict) -> bool:
        """Called once should_predict() allows a re-prediction. Skips the
        actual model call when the traffic hasn't moved enough to be worth
        re-validating, still forcing one past PREDICTION_MAX_INTERVAL_SECONDS.
        """
        if cached is None:
            return True
        ts, _label, _proba, prev_means = cached
        if (time.monotonic() - ts) >= PREDICTION_MAX_INTERVAL_SECONDS:
            return True
        for metric in UE_METRICS:
            # NaN is truthy, so `x or 0.0` wouldn't catch a present-but-NaN
            # value (metric not reported this window) -- treat it as 0.0
            # explicitly, same convention as build_feature_windows().
            std_now = stats.get(f"{metric}_std", 0.0)
            std_now = 0.0 if pd.isna(std_now) else std_now
            threshold = max(std_now, PREDICTION_STD_FLOOR) * PREDICTION_STD_Z_THRESHOLD
            mean_now = stats[f"{metric}_mean"]
            mean_now = 0.0 if pd.isna(mean_now) else mean_now
            mean_prev = prev_means[metric]
            mean_prev = 0.0 if pd.isna(mean_prev) else mean_prev
            if abs(mean_now - mean_prev) > threshold:
                return True
        return False

    def _publish_prediction(self, ue_id, state, label=None, proba=None, ts=None, prev_label=None):
        key = MENTALIST_PREDICTION_KEY_FMT.format(ue_id=ue_id)
        mapping = {
            "state": state,
            "ts": ts or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "ts_epoch": time.time(),
        }
        if label is not None:
            mapping["predicted_class"] = label
            mapping["confidence"] = proba.get(label, max(proba.values()))
            mapping["proba"] = json.dumps(proba)
        # Built separately from `mapping`, not json.dumps(mapping): proba is
        # already a JSON string there, so reusing it would double-encode it.
        message = {"ue_id": ue_id, "state": mapping["state"], "ts": mapping["ts"], "ts_epoch": mapping["ts_epoch"]}
        if label is not None:
            message["predicted_class"] = label
            message["confidence"] = mapping["confidence"]
            message["proba"] = proba
        try:
            pipe = self.r.pipeline()
            pipe.hset(key, mapping=mapping)
            pipe.expire(key, MENTALIST_TTL_SECONDS)
            pipe.sadd(MENTALIST_PREDICTIONS_SET_KEY, ue_id)
            if label is not None:
                pipe.sadd(MENTALIST_PREDICTIONS_CLASS_KEY_FMT.format(predicted_class=label), ue_id)
                # Move the id out of its previous class set immediately --
                # nothing left in this repo self-heals a stale double-listing.
                if prev_label is not None and prev_label != label:
                    pipe.srem(MENTALIST_PREDICTIONS_CLASS_KEY_FMT.format(predicted_class=prev_label), ue_id)
            pipe.publish(MENTALIST_PREDICTIONS_CHANNEL, json.dumps(message))
            pipe.execute()
        except redis.RedisError as e:
            print(f"WARN: failed to publish mentalist prediction for ue={ue_id} to dbaas: {e}")

    def _handle_sample(self, ue_id, sample, timestamp):
        with self._buffers_lock:
            buf = self._buffers.setdefault(ue_id, deque(maxlen=WINDOW_SECONDS))
            buf.append(sample)
            window_full = len(buf) >= buf.maxlen
            time_ready = self.should_predict(ue_id, buf)
            cached = self._last_prediction.get(ue_id)
            window = list(buf)

        if not window_full:
            self._publish_prediction(ue_id, "WARMING_UP", ts=timestamp)
            return

        # Stats are only needed once the time floor allows a re-prediction.
        stats = window_features(pd.DataFrame(window), UE_METRICS) if time_ready else None
        recompute = time_ready and self._should_recompute(cached, stats)

        prev_label = cached[1] if cached else None

        if recompute:
            label, proba = predict_from_samples(window, model_name=self.model_name)
            print(f"UE {ue_id}: predicted={label} proba={proba}")
            feature_means = {m: stats[f"{m}_mean"] for m in UE_METRICS}
            with self._buffers_lock:
                self._last_prediction[ue_id] = (time.monotonic(), label, proba, feature_means)
        else:
            # Gated: republish the last real prediction to refresh its TTL.
            with self._buffers_lock:
                _, label, proba, _ = self._last_prediction[ue_id]

        self._publish_prediction(ue_id, "ACTIVE", label=label, proba=proba, ts=timestamp, prev_label=prev_label)

    def _on_kpm_user_update(self, payload: str):
        """payload is "<e2_node_id>:<ue_id>", published on KPM_USERS_CHANNEL.
        Reads the matching kpm:user:<payload> hash and feeds _handle_sample
        the raw ue_id, dropping the e2_node_id prefix (see _buffers in
        __init__ for the multi-node caveat).
        """
        try:
            state = self.r.hgetall(f"kpm:user:{payload}")
        except redis.RedisError as e:
            print(f"WARN: failed to hgetall kpm:user:{payload}: {e}")
            return
        if not state:
            # TTL'd out / evicted between publish and our read -- skip silently.
            return

        timestamp = state.get("ts") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Hash fields come back as strings; coerce to float for the model,
        # skipping anything missing/unparseable rather than erroring.
        sample = {}
        for metric in UE_METRICS:
            raw = state.get(metric)
            if raw in (None, ""):
                continue
            try:
                sample[metric] = float(raw)
            except (TypeError, ValueError):
                continue

        _e2_node_id, ue_id = payload.split(":", 1)
        self._handle_sample(ue_id, sample, timestamp)

    def _consume_kpm_updates(self):
        """Reconnect-with-backoff pubsub loop on kpm:users:updates. Polls with
        a timeout rather than blocking on pubsub.listen() so self._shutdown
        is checked every SUBSCRIBER_POLL_TIMEOUT_S and the loop exits promptly
        on signal.
        """
        backoff = SUBSCRIBER_BACKOFF_INITIAL_S
        while not self._shutdown.is_set():
            try:
                conn = redis.Redis(host=DBAAS_HOST, port=DBAAS_PORT,
                                    decode_responses=True, socket_connect_timeout=3,
                                    socket_keepalive=True)
                pubsub = conn.pubsub()
                pubsub.subscribe(KPM_USERS_CHANNEL)
                print(f"Subscribed to '{KPM_USERS_CHANNEL}', waiting for UE updates...")
                backoff = SUBSCRIBER_BACKOFF_INITIAL_S

                while not self._shutdown.is_set():
                    msg = pubsub.get_message(timeout=SUBSCRIBER_POLL_TIMEOUT_S)
                    if msg is None or msg["type"] != "message":
                        continue
                    try:
                        self._on_kpm_user_update(msg["data"])
                    except redis.RedisError:
                        # Let a real connection problem propagate to the
                        # outer except below, which handles reconnect/backoff.
                        raise
                    except Exception as e:
                        # One bad sample must not take down the whole
                        # process -- that would silently stop refreshing
                        # every other UE's prediction TTL too, not just the
                        # broken one's.
                        print(f"WARN: failed to process kpm:users:updates message {msg['data']!r}: {e}")
                        continue

                pubsub.close()
                conn.close()
            except redis.RedisError as e:
                print(f"WARN: kpm:users:updates subscriber lost connection ({e}); "
                      f"reconnecting in {backoff:.0f}s...")
                time.sleep(backoff)
                backoff = min(backoff * 2, SUBSCRIBER_BACKOFF_MAX_S)

        print("mentalist consumer loop exiting (shutdown requested).")


def main():
    parser = argparse.ArgumentParser(description="mentalist real-time traffic-classifier xApp")
    parser.add_argument(
        "--model", type=str, default=MENTALIST_MODEL,
        help="Trained model to run (decision_tree/random_forest/forwconv/resconv/tractor_cnn); "
             "defaults to $MENTALIST_MODEL, or artifacts/metrics.json's selected_model if unset",
    )
    args = parser.parse_args()

    xapp = MentalistXapp(model_name=args.model)

    def _handle_signal(signum, _frame):
        print(f"Received signal {signum}, shutting down...")
        xapp._shutdown.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    xapp._consume_kpm_updates()  # blocks until _shutdown is set
    print("mentalist_xapp stopped.")


if __name__ == "__main__":
    main()
