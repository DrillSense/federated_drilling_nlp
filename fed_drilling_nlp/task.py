"""DrillSense Fed-Drilling-NLP: Model, data, and training utilities.

This module defines a lightweight Transformer-based text classifier for
drilling report activity classification. The model learns to categorize
entries from Daily Drilling Reports (DDRs) into operational activity types.

Daily Drilling Reports are the primary record of what happens on a rig.
They contain free-text descriptions of activities, problems, and decisions.
These reports are highly confidential — operators never share them. But a
federated model can learn the language of drilling operations across
multiple operators without any report leaving its source.

Activity classes:
    0: Drilling Ahead
    1: Tripping In/Out
    2: Circulating / Conditioning Mud
    3: Casing / Cementing
    4: BHA Change / Equipment
    5: Well Control Event
    6: NPT / Waiting on Weather
    7: Logging / Survey

In production, replace the synthetic data generator with a loader that
reads actual DDR text files from public sources such as data.gov or
the Utah FORGE project.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from collections import Counter


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class DrillingTextClassifier(nn.Module):
    """Lightweight Transformer encoder for drilling report classification.

    Uses a simple embedding + positional encoding + transformer encoder
    architecture, suitable for short text classification tasks.
    """

    def __init__(
        self,
        vocab_size: int = 2000,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        max_seq_length: int = 64,
        num_classes: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_encoding = nn.Embedding(max_seq_length, embed_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        # enable_nested_tensor=False avoids the prototype nested-tensor
        # code path triggered by src_key_padding_mask in PyTorch <2.1.
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch, seq_length) — token IDs
        seq_len = x.size(1)
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)
        embedded = self.embedding(x) + self.pos_encoding(positions)

        # Create padding mask (0 = padding)
        padding_mask = (x == 0)
        encoded = self.transformer(embedded, src_key_padding_mask=padding_mask)

        # Mean pooling over non-padded positions
        mask = (~padding_mask).unsqueeze(-1).float()
        pooled = (encoded * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        return self.classifier(pooled)


# ---------------------------------------------------------------------------
# Synthetic DDR data generator
# ---------------------------------------------------------------------------

ACTIVITY_CLASSES = [
    "Drilling Ahead",
    "Tripping In/Out",
    "Circulating / Conditioning Mud",
    "Casing / Cementing",
    "BHA Change / Equipment",
    "Well Control Event",
    "NPT / Waiting on Weather",
    "Logging / Survey",
]

# Vocabulary of drilling terms organized by activity type.
# Each activity has characteristic vocabulary that the model learns.
ACTIVITY_VOCAB = {
    0: [  # Drilling Ahead
        "drilling", "ahead", "formation", "depth", "rop", "penetration",
        "bit", "weight", "torque", "rpm", "footage", "drilled", "interval",
        "sand", "shale", "limestone", "continued", "progress", "rate",
        "rotary", "slide", "curve", "lateral", "vertical", "build",
        "motor", "survey", "inclination", "azimuth", "connection",
    ],
    1: [  # Tripping
        "trip", "tripping", "pull", "pulled", "run", "running", "pipe",
        "stand", "stands", "hole", "surface", "bottom", "bha", "string",
        "out", "back", "broke", "connection", "slips", "elevator",
        "kelly", "topdrive", "rack", "lay", "down", "pick", "up",
    ],
    2: [  # Circulating
        "circulate", "circulating", "condition", "conditioning", "mud",
        "fluid", "returns", "clean", "cleaning", "hole", "sweep",
        "pill", "bottoms", "pump", "pumping", "flow", "rate", "pressure",
        "annular", "viscosity", "weight", "density", "gel", "yield",
    ],
    3: [  # Casing / Cementing
        "casing", "cement", "cementing", "liner", "hanger", "shoe",
        "float", "collar", "centralizer", "spacer", "slurry", "plug",
        "bump", "woc", "waiting", "set", "squeeze", "job", "stage",
        "surface", "intermediate", "production", "conductor", "string",
    ],
    4: [  # BHA Change / Equipment
        "bha", "change", "assembly", "stabilizer", "motor", "mwd",
        "lwd", "tool", "equipment", "nipple", "crossover", "sub",
        "jar", "accelerator", "reamer", "bit", "replace", "install",
        "rig", "repair", "maintenance", "pump", "swivel", "kelly",
    ],
    5: [  # Well Control
        "kick", "well", "control", "shut", "pressure", "gain", "loss",
        "kill", "weight", "heavy", "mud", "blowout", "preventer", "bop",
        "annular", "rams", "choke", "manifold", "pit", "volume",
        "flow", "check", "trip", "tank", "influx", "gas", "alert",
    ],
    6: [  # NPT / Waiting
        "npt", "waiting", "weather", "downtime", "repair", "stuck",
        "fishing", "lost", "circulation", "washout", "twist", "off",
        "failure", "delay", "standby", "rig", "equipment", "mechanical",
        "electrical", "crew", "change", "supply", "boat", "helicopter",
    ],
    7: [  # Logging / Survey
        "log", "logging", "survey", "wireline", "run", "gamma", "ray",
        "resistivity", "density", "neutron", "sonic", "caliper", "mwd",
        "gyro", "directional", "inclination", "azimuth", "dip", "image",
        "formation", "evaluation", "petrophysical", "correlation", "depth",
    ],
}

# Build a flat vocabulary with indices
_all_words = set()
for words in ACTIVITY_VOCAB.values():
    _all_words.update(words)
# Add common filler words
_filler = [
    "the", "at", "to", "from", "with", "and", "of", "in", "on", "for",
    "ft", "hrs", "hr", "min", "psi", "gpm", "ppg", "bbl", "total",
    "approximately", "then", "after", "before", "during", "while",
    "started", "completed", "performed", "observed", "noted", "reported",
]
_all_words.update(_filler)
WORD_TO_IDX = {w: i + 1 for i, w in enumerate(sorted(_all_words))}  # 0 = padding
VOCAB_SIZE = len(WORD_TO_IDX) + 1


def _generate_report_entry(
    activity_class: int,
    rng: np.random.Generator,
    max_length: int = 64,
) -> list[int]:
    """Generate a synthetic DDR entry as a sequence of token IDs."""
    # Mix activity-specific words with filler
    activity_words = ACTIVITY_VOCAB[activity_class]
    n_activity = rng.integers(5, 15)
    n_filler = rng.integers(3, 10)

    words = list(rng.choice(activity_words, size=min(n_activity, len(activity_words)), replace=True))
    words += list(rng.choice(_filler, size=n_filler, replace=True))
    rng.shuffle(words)

    tokens = [WORD_TO_IDX.get(w, 1) for w in words[:max_length]]

    # Pad to max_length
    if len(tokens) < max_length:
        tokens += [0] * (max_length - len(tokens))

    return tokens


def _generate_well_reports(
    n_samples: int = 800,
    max_length: int = 64,
    seed: int = 42,
    class_weights: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic DDR entries for one well/operator.

    Different wells/operators have different activity distributions.
    For example, a development well spends more time drilling ahead,
    while an exploration well does more logging.
    """
    rng = np.random.default_rng(seed)
    n_classes = len(ACTIVITY_CLASSES)

    if class_weights is None:
        class_weights = [1.0] * n_classes
    probs = np.array(class_weights) / sum(class_weights)

    X_list = []
    y_list = []

    for _ in range(n_samples):
        cls = rng.choice(n_classes, p=probs)
        tokens = _generate_report_entry(cls, rng, max_length)
        X_list.append(tokens)
        y_list.append(cls)

    return np.array(X_list, dtype=np.int64), np.array(y_list, dtype=np.int64)


# Different well types have different activity distributions
WELL_TYPE_WEIGHTS = [
    [3.0, 1.5, 1.0, 1.5, 1.0, 0.3, 0.5, 0.5],  # Development well
    [1.5, 1.0, 1.0, 0.5, 1.0, 0.2, 0.5, 3.0],  # Exploration well
    [2.0, 2.0, 1.5, 2.0, 1.5, 0.5, 1.0, 0.5],  # Workover
    [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0],  # Problematic well
    [2.5, 1.0, 1.0, 3.0, 1.0, 0.2, 0.3, 0.5],  # Casing-heavy program
]


def load_demo_data(
    batch_size: int = 32,
    max_seq_length: int = 64,
) -> tuple[DataLoader, DataLoader]:
    """Generate a single-node demo dataset for Deployment mode.

    Used when the app runs on a real SuperNode that does not receive
    partition-id / num-partitions from a Simulation Engine. The demo
    data is synthetic and balanced across all 8 activity classes, so
    that a new node can participate in federated rounds immediately
    without requiring any pre-existing report files.

    In production, replace this function with a loader that reads
    actual DDR text from a local file (e.g., a CSV with 'text' and
    'label' columns produced by `flwr-datasets create`).

    Returns:
        Tuple of (train_loader, test_loader).
    """
    return load_data(
        partition_id=0,
        num_partitions=1,
        batch_size=batch_size,
        max_seq_length=max_seq_length,
    )


def load_data(
    partition_id: int,
    num_partitions: int = 5,
    batch_size: int = 32,
    max_seq_length: int = 64,
) -> tuple[DataLoader, DataLoader]:
    """Load and partition DDR data for a federated client.

    Each partition simulates a different operator or well type with
    different activity distributions and reporting styles.

    Args:
        partition_id: Client/operator index (0-based).
        num_partitions: Total number of federated clients. Used in the
            seed so that partition datasets remain disjoint regardless
            of how many clients are deployed.
        batch_size: Training batch size.
        max_seq_length: Maximum token sequence length per DDR entry.

    Returns:
        Tuple of (train_loader, test_loader).
    """
    seed = partition_id + num_partitions * 3000
    weights = WELL_TYPE_WEIGHTS[partition_id % len(WELL_TYPE_WEIGHTS)]
    X, y = _generate_well_reports(
        n_samples=800,
        max_length=max_seq_length,
        seed=seed,
        class_weights=weights,
    )

    # 80/20 split
    split = int(0.8 * len(X))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    test_ds = TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size)

    return train_loader, test_loader


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def train(
    net: nn.Module,
    train_loader: DataLoader,
    epochs: int = 1,
    lr: float = 0.001,
    device: str = "cpu",
) -> float:
    """Train the model for one or more local epochs."""
    net.to(device)
    net.train()
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    n_batches = 0
    for _ in range(epochs):
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = net(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(n_batches, 1)


def evaluate(
    net: nn.Module,
    test_loader: DataLoader,
    device: str = "cpu",
) -> tuple[float, float, int]:
    """Evaluate the model on a test set.

    Returns:
        Tuple of (loss, accuracy, num_samples).
    """
    net.to(device)
    net.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            logits = net(X_batch)
            total_loss += criterion(logits, y_batch).item() * len(X_batch)
            preds = logits.argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            total += len(y_batch)

    accuracy = correct / max(total, 1)
    avg_loss = total_loss / max(total, 1)
    return avg_loss, accuracy, total


_BN_BUFFER_SUFFIXES = ("running_mean", "running_var", "num_batches_tracked")


def get_weights(net: nn.Module) -> list[np.ndarray]:
    """Extract learnable parameters as a list of NumPy arrays.

    BatchNorm running statistics (running_mean, running_var,
    num_batches_tracked) are intentionally excluded: they are local
    statistics that should not be averaged across clients in FedAvg.
    """
    return [
        val.cpu().numpy()
        for name, val in net.state_dict().items()
        if not name.endswith(_BN_BUFFER_SUFFIXES)
    ]


def set_weights(net: nn.Module, weights: list[np.ndarray]) -> None:
    """Load learnable parameters from a list of NumPy arrays.

    BatchNorm running statistics are left unchanged so each client
    retains its own locally-computed batch statistics.
    """
    keys = [
        name for name in net.state_dict().keys()
        if not name.endswith(_BN_BUFFER_SUFFIXES)
    ]
    state_dict = net.state_dict()
    state_dict.update({k: torch.from_numpy(v.copy()) for k, v in zip(keys, weights)})
    net.load_state_dict(state_dict, strict=True)
