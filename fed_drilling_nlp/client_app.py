"""DrillSense Fed-Drilling-NLP: Flower ClientApp.

Each client represents a different operator or well program with its own
collection of daily drilling reports. Clients train a local text
classifier and share only model weight updates — never report text.
"""

import torch
from flwr.client import ClientApp, NumPyClient
from flwr.common import Context

from fed_drilling_nlp.task import (
    VOCAB_SIZE,
    DrillingTextClassifier,
    evaluate,
    get_weights,
    load_data,
    load_demo_data,
    set_weights,
    train,
)


class DrillingNLPClient(NumPyClient):
    """Flower client for federated drilling report classification."""

    def __init__(
        self,
        train_loader,
        test_loader,
        learning_rate: float,
        embed_dim: int,
        max_seq_length: int,
        num_classes: int,
    ):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = DrillingTextClassifier(
            vocab_size=VOCAB_SIZE,
            embed_dim=embed_dim,
            max_seq_length=max_seq_length,
            num_classes=num_classes,
        ).to(self.device)
        self.learning_rate = learning_rate
        self.train_loader = train_loader
        self.test_loader = test_loader

    def get_parameters(self, config):
        return get_weights(self.net)

    def fit(self, parameters, config):
        set_weights(self.net, parameters)
        loss = train(
            self.net,
            self.train_loader,
            epochs=1,
            lr=self.learning_rate,
            device=self.device,
        )
        return get_weights(self.net), len(self.train_loader.dataset), {"train_loss": loss}

    def evaluate(self, parameters, config):
        set_weights(self.net, parameters)
        loss, accuracy, n = evaluate(self.net, self.test_loader, device=self.device)
        return float(loss), n, {"accuracy": float(accuracy)}


def client_fn(context: Context):
    """Construct a Flower client, handling both Simulation and Deployment.

    In Simulation mode the Flower Simulation Engine injects partition-id
    and num-partitions into node_config, so each virtual SuperNode gets
    a distinct partition of the synthetic dataset.

    In Deployment mode those keys are absent. The client falls back to
    load_demo_data(), which generates a synthetic DDR dataset for a
    single standalone node. Replace load_demo_data() with a real data
    loader once you have actual drilling reports available locally.
    """
    cfg = context.run_config
    learning_rate = float(cfg.get("learning-rate", 0.001))
    batch_size = int(cfg.get("batch-size", 32))
    embed_dim = int(cfg.get("embed-dim", 128))
    max_seq_length = int(cfg.get("max-seq-length", 64))
    num_classes = int(cfg.get("num-classes", 8))

    if "partition-id" in context.node_config and "num-partitions" in context.node_config:
        partition_id = context.node_config["partition-id"]
        num_partitions = context.node_config["num-partitions"]
        train_loader, test_loader = load_data(
            partition_id=partition_id,
            num_partitions=num_partitions,
            batch_size=batch_size,
            max_seq_length=max_seq_length,
        )
    else:
        train_loader, test_loader = load_demo_data(
            batch_size=batch_size,
            max_seq_length=max_seq_length,
        )

    return DrillingNLPClient(
        train_loader=train_loader,
        test_loader=test_loader,
        learning_rate=learning_rate,
        embed_dim=embed_dim,
        max_seq_length=max_seq_length,
        num_classes=num_classes,
    ).to_client()


# Flower ClientApp
app = ClientApp(client_fn=client_fn)
