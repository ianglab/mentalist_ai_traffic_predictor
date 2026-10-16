# mentalist

Real-time traffic classifier (VOD / OC / CG / IDLE) for E2SM-KPM UE metrics in the
O-RAN near-RT RIC. `mentalist` never talks to E2/RMR itself: it reads
per-UE KPM counters that another xApp already publishes to the shared
`dbaas` Redis, classifies each UE's short-term traffic pattern with a model
trained offline on labeled sessions, and republishes the result (state +
predicted class + confidence) back into Redis for anything else -- a
dashboard, a policy xApp -- to consume directly (see "Redis schema" below).

## System overview

Two independent processes, connected only through the shared `dbaas`
Redis (no direct RPC/import between them):

```
kpm_mon_mentalist_provider_xapp.py    (owns the E2SM-KPM subscription)
        |  publishes kpm:user:<id> hashes + kpm:users:updates pub/sub
        v
      dbaas Redis
        ^
        |  mentalist_xapp.py reads kpm:user:<id>, buffers, classifies
        |  publishes mentalist:prediction:<id> hashes + pub/sub + per-class sets
```

- **`kpm_mon_mentalist_provider_xapp.py`** (this directory) is the only
  process here that actually subscribes to E2. It keeps an
  E2SM-KPM Report Style 5 subscription open, scoped to the UEs it finds
  registered on the target cell (a brief internal Style 3 discovery pass
  supplies that UE ID list -- Style 5, unlike Style 3/4, can only report on
  UE IDs it's explicitly given). It imports the shared RIC xApp framework
  (`xApps/python/lib/`) from one directory up. `kpm_mon_multiple_cell_xapp.py`
  (`xApps/python/`) publishes the same schema and can be used instead if you
  need multi-cell coverage rather than this single-cell, registered-UEs-only
  subscription.
- **`mentalist_xapp.py`** (this directory) has no E2/RMR dependency of its
  own. It subscribes to a Redis pub/sub channel, buffers each UE's samples
  into a rolling window, runs the trained model once a window fills, and
  publishes the prediction. See "Real-time inference" below.

Both are lightweight per-UE Redis consumers/producers, not E2/RMR-heavy
processes in their own right (E2 subscription duty is centralized in the
provider xApp) -- so they deliberately share a container/process model
instead of each getting its own standalone deployment (own Dockerfile, own
IP, own RMR/E2AP subscription): both run inside the shared
`python_xapp_runner` container as separate `docker compose exec` processes.

## Repository layout

```
mentalist/
├── mentalist_xapp.py        # real-time xApp: buffer, prediction gate, publish predictions
├── kpm_mon_mentalist_provider_xapp.py  # owns the E2SM-KPM subscription, feeds mentalist_xapp.py via Redis
├── requirements-runtime.txt  # pinned deps for the two files above (real-time, Python 3.8)
├── requirements.txt          # deps for the offline pipeline below (dev machine, any Python 3)
├── mentalist_dataset.csv     # labeled long-format dataset the offline pipeline trains on
├── artifacts/                 # trained models + plots + metrics (see below)
└── src/                       # plain modules (no package/__init__.py), all on one sys.path
    ├── config.py               # paths, metric names, windowing/split constants, Redis keys
    ├── features.py             # windowing + mean/std/min/max/delta feature engineering (tabular models)
    ├── sequence_features.py     # raw per-timestep sequence windows + min-max norm (CNN baselines)
    ├── train.py                 # CLI: tune + fit + persist Decision Tree / Random Forest
    ├── evaluate.py               # CLI: score every persisted tabular model on held-out sessions
    ├── inference.py               # predict_from_samples: the shared, framework-agnostic entry point
    ├── cnn_models.py               # ForwConv/ResConv (UNICORN) + TractorConvNN (TRACTOR) architectures
    ├── train_cnn.py                # CLI: train the three CNN baselines
    └── evaluate_cnn.py             # CLI: score the CNN baselines + accuracy-vs-epoch plots
```

## Offline training pipeline

`src/train.py` reads a labeled long-format CSV (default
`mentalist_dataset.csv`; pass `--csv path/to/new.csv` for a different
export): one row per `(session_id, ue_id, timestamp)`, columns
`timestamp,session_id,ue_id,label,<UE_METRICS...>`.

**Features** (`src/features.py`): samples arrive ~1/second. Each UE's
timeline is cut into fixed, non-overlapping (`WINDOW_SECONDS ==
STEP_SECONDS`, currently **8s**) windows, and for each of the 7 tracked
metrics (`config.UE_METRICS`) five stats are computed: `mean`, `std`,
`min`, `max`, and `delta` (last valid sample minus first valid sample in
the window, capturing short-term trend). `WINDOW_SECONDS = 8` was chosen
via a tuned grouped-CV search over candidate window sizes.

**Model registry** (`src/train.py`): a small `ModelSpec` registry currently
holds two candidates -- `decision_tree` and `random_forest` -- on the same
flat feature vector. Each is tuned independently with Optuna (TPE sampler)
under `StratifiedGroupKFold` cross-validation grouped by `session_id`
(never split a session's own windows across train/val), scored on
macro-F1, then refit on the full training split. **Every** candidate is
persisted, not just the best one -- `artifacts/<model_name>/model.joblib`
(e.g. `artifacts/decision_tree/model.joblib`) -- so they can be compared
side by side rather than only ever seeing one auto-selected model.
`artifacts/label_encoder.joblib`/`feature_cols.joblib`/`test_sessions.joblib`
are shared across all of them (same label space/feature schema).
`artifacts/metrics.json`'s `selected_model` records whichever scored best on
CV -- that's the default `inference.py` loads when no `model_name` is given.
(An earlier `knn` entry was removed -- it was only ever a tabular
placeholder standing in for the CNN baselines below, not a candidate meant
to ship.)

**Evaluation** (`src/evaluate.py`): scores every persisted model on the
held-out `config.TEST_SESSIONS` (4 sessions, one pure session per class,
picked explicitly rather than randomly since a random split over only 12
sessions can easily drop CG -- its data lives in just 4 of them -- or IDLE,
which has only two: `30_idle_3` trains, `31_idle_3` tests),
writing `artifacts/<model_name>/confusion_matrix.png` (titled e.g.
`"Decision Tree Test"`) and, where the model exposes it,
`artifacts/<model_name>/feature_importances.png`.

## CNN baselines

`src/sequence_features.py`/`src/cnn_models.py`/`src/train_cnn.py`/`src/evaluate_cnn.py`
train and evaluate three published-architecture CNN baselines on the same
dataset and the same held-out `config.TEST_SESSIONS`, for direct comparison
against the tabular models above -- original from-scratch reimplementations
(not vendored upstream code) of:

- **ForwConvNet** / **ResConvNet** -- from UNICORN (N. Soltani et al.,
  ICMLCN 2025, `github.com/nasimsoltani/unicorn`). Classification head
  only here (no OOD/triplet-loss branch).
- **TractorConvNN** -- from TRACTOR (GENESYS Lab,
  `github.com/genesys-neu/TRACTOR`), its single-conv-layer CNN.

Adapted to mentalist's actual data rather than the papers' own (17 metrics,
64-sample windows): `num_feats=7` (`config.UE_METRICS`), window length
defaults to `WINDOW_SECONDS` (8), 4 classes (`VOD`/`OC`/`CG`/`IDLE`, not the
papers' own taxonomies). Per-metric min-max normalization is fit on the
training split only and persisted per model. Training uses the same
class-balanced loss weighting as the tabular models' `class_weight`
("balanced") -- without it, all three CNNs were observed to collapse to
ignoring CG (the thinnest class) entirely despite it being reasonably
represented in absolute window count.

```bash
python src/train_cnn.py       # trains forwconv, resconv, tractor_cnn
python src/evaluate_cnn.py    # confusion matrix + accuracy-vs-epoch plot per model
```

Artifacts land in `artifacts/<model_name>/`: `model.pt`, `config.json`
(architecture, window length, class order), `normalization.json`,
`history.json` (per-epoch train/val loss + accuracy -- what
`accuracy_epochs.png` plots), `confusion_matrix.png`. All three are also
wired into real-time inference (`src/inference.py`'s `_predict_cnn`,
selectable via `mentalist_xapp.py --model`) -- see "Real-time inference"
and "Running it" below. That real-time path requires the window length to
match `config.json`'s `window_seconds` exactly (true today: both default
to `WINDOW_SECONDS`), unlike the tabular models' more tolerant windowing.

## Real-time inference

`mentalist_xapp.py` subscribes to `kpm:users:updates`; on each
`"<e2_node_id>:<ue_id>"` message it reads the matching `kpm:user:<...>`
hash, coerces the tracked metrics to floats, and hands the sample to
per-UE handling. Which trained model actually runs is picked once at
startup (`--model` / `$MENTALIST_MODEL`, see "Running it") and used for
every UE for the life of the process -- there's no per-UE or mid-run model
switching.

**Idle handling.** `IDLE` is a learned class, not a rule. It used to be a
hardcoded gate (zero DL/UL throughput short-circuited before the model
ran, because a model that had never seen idle data predicted VOD at
`proba 1.0` on an all-zero window). Sessions `30_idle_3`/`31_idle_3` now
provide real labeled idle traffic (mostly zero throughput with occasional
background bursts), so every sample -- idle or not -- goes through the same
buffer -> window -> model path, and an idle UE is published as
`state="ACTIVE"`, `predicted_class="IDLE"`. Consequences worth knowing: a
`state` of `IDLE` no longer exists (only `WARMING_UP`/`ACTIVE`); a
subscribed UE id with no real DRB context (the provider xApp reports one
for every id it subscribes to) is no longer silently dropped -- it's
classified `IDLE` like any other quiet UE; and buffers/cached predictions
are no longer cleared on a traffic gap.

**Adaptive prediction gate.** Once a UE's window is full, two layers
decide whether to actually re-run the model:
1. **Time floor** (`should_predict`, `PREDICTION_INTERVAL_SECONDS = 8s`):
   never re-predict more often than this, regardless of anything else.
2. **Std-based change check** (`_should_recompute`, layered on top): once
   the floor allows it, only actually re-run the model if at least one
   tracked metric's mean has moved by more than
   `PREDICTION_STD_Z_THRESHOLD` (1.0) standard deviations of that same
   window since the last real prediction (`PREDICTION_STD_FLOOR` guards
   near-zero-std metrics from being tripped by noise) -- i.e. skip
   recomputing when the traffic genuinely hasn't changed. A
   `PREDICTION_MAX_INTERVAL_SECONDS` (60s) ceiling forces a re-validation
   regardless, so a UE can't get stuck on one stale label forever.

Whether or not the model actually re-runs, `mentalist_xapp.py` republishes
`state="ACTIVE"` with the current (possibly cached) label every time a
sample arrives, refreshing the Redis TTL -- a consumer polling it always
sees a live, if not brand-new, prediction.

### Redis schema

**Consumed** (owned/published by `kpm_mon_mentalist_provider_xapp.py`, not mentalist):
- `kpm:users:updates` (pub/sub channel) -- one message per UE update, payload `"<e2_node_id>:<ue_id>"`.
- `kpm:user:<e2_node_id>:<ue_id>` (hash, 5s TTL) -- `serving_cell`, `ts`, `ts_epoch`, plus the latest value of each reported KPM metric. mentalist only reads the metrics listed in `src/config.py`'s `UE_METRICS`.

**Published** (owned by mentalist -- key/channel names live in `config.py`).
mentalist strips the `e2_node_id:` prefix off the id before using it here
(`_on_kpm_user_update`) -- safe only because the provider xApp is pinned to
a single `--e2_node_id`; revisit if multi-node support returns:
- `mentalist:predictions:updates` (pub/sub channel) -- one JSON message per UE update: `ue_id`, `state`, `ts`, `ts_epoch`, and when `state == ACTIVE`: `predicted_class`, `confidence`, `proba` (a nested object, not a JSON string).
- `mentalist:prediction:<ue_id>` (hash, 5s TTL) -- `state` (`WARMING_UP` / `ACTIVE`), `ts`, `ts_epoch`, and when `state == ACTIVE`: `predicted_class`, `confidence`, `proba` (JSON).
- `mentalist:predictions:all` (set) -- every `ue_id` mentalist has ever confirmed as real traffic.
- `mentalist:predictions:class:<predicted_class>` (set, one per `config.CLASSES` value, e.g. `mentalist:predictions:class:VOD`) -- `ue_id`s currently classified as that class. `_publish_prediction` moves an id out of its previous class set the instant the label changes, so a UE is never listed in two class sets at once.

There's no reader process left in this repo to query these with (see below)
-- both sets are plain Redis SETs, meant to be read directly, e.g.:

```bash
redis-cli SMEMBERS mentalist:predictions:all                 # every known UE
redis-cli HGETALL mentalist:prediction:<ue_id>                # one UE
redis-cli SMEMBERS mentalist:predictions:class:VOD            # every UE currently predicted VOD
```

Neither set is pruned once a UE stops sending samples entirely (its
`mentalist:prediction:<ue_id>` hash TTLs out, but the id lingers in
`mentalist:predictions:all`/`...:class:<x>` until it shows up again) --
there used to be a reader (`mentalist_query_api.py`, removed) that
opportunistically self-healed this on every read; nothing does that now.
Filter out entries whose hash has expired if that staleness matters to your
use case.

## Running it

```bash
# One-time per container lifetime: install mentalist's runtime deps
docker compose exec python_xapp_runner pip install -r mentalist/requirements-runtime.txt

# Start the metrics producer
docker compose exec python_xapp_runner ./mentalist/kpm_mon_mentalist_provider_xapp.py

# Start mentalist (separate shell), consuming that producer's Redis output.
# --model picks which trained model runs (decision_tree/random_forest/
# forwconv/resconv/tractor_cnn); defaults to artifacts/metrics.json's
# selected_model if omitted. $MENTALIST_MODEL works the same way, for when
# you'd rather not repeat the flag on every invocation.
docker compose exec python_xapp_runner ./mentalist/mentalist_xapp.py --model tractor_cnn
```

(`python_xapp_runner`'s bind mount is `./xApps/python` -> `/opt/xApps`, and
`docker compose exec`'s default working directory there is `/opt/xApps` --
same as the existing `./kpm_mon_xapp.py`-style invocations in the top-level
`oran-sc-ric/README.md`.)

## Training / retraining

The shared xApp image (`ric/images/ric-plt-xapp-frame-py/Dockerfile`) is
`python:3.8-slim`, so every model under `artifacts/<model_name>/model.joblib`
must be trained under the same Python 3.8 / numpy / pandas / scikit-learn /
joblib versions pinned in `requirements-runtime.txt` -- not on whatever's
convenient on a dev machine. Retrain inside `python_xapp_runner` itself so
the pickles are guaranteed loadable there:

```bash
docker compose exec python_xapp_runner \
    pip install -r mentalist/requirements-runtime.txt optuna matplotlib scikit-learn
docker compose exec -w /opt/xApps/mentalist python_xapp_runner python3 src/train.py
docker compose exec -w /opt/xApps/mentalist python_xapp_runner python3 src/evaluate.py
```

(`optuna`/`matplotlib` are training-only -- see `requirements.txt` -- and
intentionally not part of `requirements-runtime.txt`.) After retraining,
update the pinned versions in `requirements-runtime.txt` to match whatever
`pip` actually resolved, so a future `pip install` can't silently drift to
a version the committed models weren't pickled with.

`src/train.py`/`src/evaluate.py` both read the same
labeled long-format dataset CSV (default `mentalist_dataset.csv`) -- pass
`--csv path/to/new.csv` to train on a new export instead. The earlier
per-session `labels.yaml`/`dataset/*.json` format this CSV superseded has
been removed from the repo -- nothing under `src/` read it anymore.
