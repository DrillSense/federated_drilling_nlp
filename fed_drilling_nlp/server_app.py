"""DrillSense Fed-Drilling-NLP: Flower ServerApp.

The server orchestrates federated averaging across operator clients
for drilling report classification. Uses FedAvg with configurable rounds.
"""

from flwr.common import Context, ndarrays_to_parameters
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg

from fed_drilling_nlp.task import VOCAB_SIZE, DrillingTextClassifier, get_weights


def _weighted_average(metrics: list[tuple[int, dict]]) -> dict:
    """Compute a weighted average of per-client scalar metrics."""
    total = sum(n for n, _ in metrics)
    return {
        key: sum(n * m[key] for n, m in metrics) / total
        for key in metrics[0][1]
    }


def server_fn(context: Context) -> ServerAppComponents:
    """Construct the Flower ServerApp components."""
    cfg = context.run_config
    num_rounds = int(cfg.get("num-server-rounds", 10))
    embed_dim = int(cfg.get("embed-dim", 128))
    max_seq_length = int(cfg.get("max-seq-length", 64))
    num_classes = int(cfg.get("num-classes", 8))

    # Initialize global model
    net = DrillingTextClassifier(
        vocab_size=VOCAB_SIZE,
        embed_dim=embed_dim,
        max_seq_length=max_seq_length,
        num_classes=num_classes,
    )
    initial_parameters = ndarrays_to_parameters(get_weights(net))

    # FedAvg strategy — aggregates accuracy and train_loss across clients
    strategy = FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=2,
        initial_parameters=initial_parameters,
        fit_metrics_aggregation_fn=_weighted_average,
        evaluate_metrics_aggregation_fn=_weighted_average,
    )

    config = ServerConfig(num_rounds=num_rounds)

    return ServerAppComponents(strategy=strategy, config=config)


# Flower ServerApp
app = ServerApp(server_fn=server_fn)
