"""CNN baselines for comparison against mentalist's own tabular models
(Decision Tree/Random Forest), reimplemented from the published architecture
descriptions -- not vendored copies of the upstream repos, since our input
shape (7 metrics, not 17; a configurable window instead of a fixed
64-sample trace) differs from both references and needs a from-scratch,
shape-derived build.

References:
  - ForwConvNet / ResConvNet: N. Soltani et al., "UNICORN", ICMLCN 2025
    (github.com/nasimsoltani/unicorn).
  - TractorConvNN: GENESYS Lab, "TRACTOR" (github.com/genesys-neu/TRACTOR).

All three are classification-only here (no OOD/triplet-loss head).
"""

import torch
import torch.nn as nn


def _flatten_dim(module: nn.Module, window_seconds: int, num_feats: int) -> int:
    """Runs a dummy [1, 1, window_seconds, num_feats] tensor through `module`
    to derive the flattened size for this input shape, instead of hardcoding
    the reference's own 64x17-derived constant."""
    with torch.no_grad():
        dummy = torch.zeros(1, 1, window_seconds, num_feats)
        out = module(dummy)
        return int(out.view(1, -1).shape[1])


class ForwConvNet(nn.Module):
    """UNICORN's ForwConvNet: input [batch, 1, window_seconds, num_feats].

    Reference pooling assumes a 64x17 input; ceil_mode=True on every
    MaxPool2d keeps pooling well-defined at mentalist's much smaller
    window (e.g. 8x7) instead of erroring once a spatial dimension
    collapses below the kernel size -- a documented adaptation, not a
    faithful reproduction of the original resolution.
    """

    def __init__(self, num_feats: int, window_seconds: int, num_classes: int, drop_prob: float = 0.25):
        super().__init__()
        channel = 32
        self.features = nn.Sequential(
            nn.Conv2d(1, channel, kernel_size=(5, 5), padding="same"),
            nn.ReLU(),
            nn.MaxPool2d((2, 2), ceil_mode=True),
            nn.Conv2d(channel, channel, kernel_size=(3, 3), padding="same"),
            nn.ReLU(),
            nn.MaxPool2d((2, 2), ceil_mode=True),
            nn.Dropout(drop_prob),
            nn.Conv2d(channel, channel, kernel_size=(3, 3), padding="same"),
            nn.ReLU(),
            nn.MaxPool2d((2, 2), ceil_mode=True),
            nn.Dropout(drop_prob),
        )
        flat_dim = _flatten_dim(self.features, window_seconds, num_feats)
        self.hidden1 = nn.Linear(flat_dim, 512)
        self.hidden2 = nn.Linear(512, 256)
        self.hidden3 = nn.Linear(256, 128)
        self.classifier_hidden = nn.Linear(128, 128)
        self.out = nn.Linear(128, num_classes)
        self.drop = nn.Dropout(drop_prob)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.drop(self.relu(self.hidden1(x)))
        x = self.drop(self.relu(self.hidden2(x)))
        feature = self.relu(self.hidden3(x))  # 128-d feature vector
        x = self.drop(self.relu(self.classifier_hidden(feature)))
        logits = self.out(x)
        return feature, logits


class ResConvNet(nn.Module):
    """UNICORN's ResConvNet: input [batch, 1, window_seconds, num_feats].
    Same ceil_mode adaptation as ForwConvNet, for the same reason."""

    def __init__(self, num_feats: int, window_seconds: int, num_classes: int, drop_prob: float = 0.25):
        super().__init__()
        channel = 32
        self.conv1 = nn.Conv2d(1, channel, kernel_size=(7, 7), padding="same")
        self.conv2 = nn.Conv2d(channel, channel, kernel_size=(5, 5), padding="same")
        self.pool1 = nn.MaxPool2d((2, 2), ceil_mode=True)
        self.pool2 = nn.MaxPool2d((3, 3), padding=1, ceil_mode=True)
        self.drop = nn.Dropout(drop_prob)
        self.relu = nn.ReLU()

        def _extractor(x):
            x = self.relu(self.conv1(x))
            x = self.pool1(x)
            for _ in range(2):
                a = x
                x = self.relu(self.conv2(x))
                x = self.relu(self.conv2(x))
                assert x.shape == a.shape, (
                    f"residual shortcut shape mismatch {x.shape} vs {a.shape} -- "
                    "conv2 uses padding='same' so this should never trigger"
                )
                x = torch.add(x, a)
                x = self.pool2(x)
                x = self.drop(x)
            return x

        self._extractor = _extractor
        flat_dim = _flatten_dim(_extractor, window_seconds, num_feats)
        self.hidden1 = nn.Linear(flat_dim, 128)
        self.hidden2 = nn.Linear(128, 128)
        self.hidden3 = nn.Linear(128, 64)
        self.out = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self._extractor(x)
        x = x.view(x.size(0), -1)
        x = self.drop(self.relu(self.hidden1(x)))
        feature = self.drop(self.relu(self.hidden2(x)))  # 128-d feature vector
        x = self.drop(self.relu(self.hidden3(feature)))
        logits = self.out(x)
        return feature, logits


class TractorConvNN(nn.Module):
    """TRACTOR's single-conv-layer CNN: input [batch, 1, window_seconds,
    num_feats]. The (4,1) kernel learns local temporal patterns per
    individual metric (metrics aren't spatially correlated along that
    axis). No pooling, matching the reference. Requires window_seconds >= 4."""

    def __init__(self, num_feats: int, window_seconds: int, num_classes: int):
        super().__init__()
        assert window_seconds >= 4, "TractorConvNN's (4,1) kernel needs window_seconds >= 4"
        self.conv1 = nn.Conv2d(1, 20, kernel_size=(4, 1))
        self.relu = nn.ReLU()
        flat_dim = _flatten_dim(nn.Sequential(self.conv1, self.relu), window_seconds, num_feats)
        self.fc1 = nn.Linear(flat_dim, 512)
        self.fc2 = nn.Linear(512, num_classes)
        self.log_softmax = nn.LogSoftmax(dim=1)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return self.log_softmax(x)


# name -> (model_cls, display_name, output_kind). output_kind distinguishes
# the (feature, logits) tuple the UNICORN models return (classified via
# cross-entropy on logits) from TractorConvNN's single log-probs tensor
# (classified via NLLLoss) -- train_cnn.py/evaluate_cnn.py branch on this.
CNN_MODEL_SPECS = {
    "forwconv": (ForwConvNet, "ForwConv", "feature_logits"),
    "resconv": (ResConvNet, "ResConv", "feature_logits"),
    "tractor_cnn": (TractorConvNN, "TRACTOR CNN", "log_softmax"),
}
