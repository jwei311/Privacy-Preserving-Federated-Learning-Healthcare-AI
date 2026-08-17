"""Central Flower server for a fast three-clinic live demonstration."""

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import flwr as fl
import torch
from flwr.common import Metrics, parameters_to_ndarrays
from flwr.server.strategy import FedProx

from task import Net, set_parameters

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

APP_DIR = Path(__file__).resolve().parent

# Bind address used by the Flower SERVER. Clients must connect to the central
# machine's reachable IP/hostname, not to 0.0.0.0.
SERVER_ADDRESS = os.getenv("FLOWER_SERVER_BIND_ADDRESS", "0.0.0.0:8080").strip()
NUM_CLIENTS = max(1, int(os.getenv("FL_NUM_CLIENTS", "3")))
NUM_ROUNDS = max(1, int(os.getenv("FL_NUM_ROUNDS", "3")))
LOCAL_EPOCHS = max(1, int(os.getenv("FL_LOCAL_EPOCHS", "1")))
FEDPROX_MU = float(os.getenv("FL_FEDPROX_MU", "0.01"))

# Keep the lightweight live-demo Flower output OUTSIDE model/.  The model/
# folder is reserved for the pretrained ResNet checkpoints shown by the UI.
MODEL_PATH = Path(
    os.getenv(
        "FL_GLOBAL_MODEL_PATH",
        str(APP_DIR / "runtime" / "test_global_model.pt"),
    )
).expanduser().resolve()


def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Dict[str, float]:
    """Aggregate numeric client metrics using each client's sample count."""
    total_examples = sum(number for number, _ in metrics)
    if total_examples == 0:
        return {}

    metric_names = {name for _, values in metrics for name in values}
    aggregated: Dict[str, float] = {}
    for name in metric_names:
        values = [
            (number, float(client_metrics[name]))
            for number, client_metrics in metrics
            if name in client_metrics
        ]
        denominator = sum(number for number, _ in values)
        if denominator:
            aggregated[name] = sum(number * value for number, value in values) / denominator
    return aggregated


def fit_config(server_round: int) -> Dict[str, fl.common.Scalar]:
    return {"local_epochs": LOCAL_EPOCHS, "server_round": server_round}


class SaveFinalFedProx(FedProx):
    """FedProx strategy that remembers the newest aggregated global model."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.final_parameters = None

    def aggregate_fit(self, server_round, results, failures):
        aggregated = super().aggregate_fit(server_round, results, failures)
        if aggregated is not None:
            self.final_parameters = aggregated[0]
            metrics = aggregated[1]
            loss = metrics.get("train_loss")
            suffix = f" | weighted train loss={loss:.4f}" if loss is not None else ""
            print(f"Round {server_round}/{NUM_ROUNDS} aggregation complete{suffix}")
        return aggregated


def save_model(strategy: SaveFinalFedProx) -> None:
    if strategy.final_parameters is None:
        print("No aggregated model was produced; nothing was saved.")
        return

    model = Net()
    arrays = parameters_to_ndarrays(strategy.final_parameters)
    set_parameters(model, arrays)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Saved final global model to {MODEL_PATH.resolve()}")


if __name__ == "__main__":
    strategy = SaveFinalFedProx(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=NUM_CLIENTS,
        min_evaluate_clients=NUM_CLIENTS,
        min_available_clients=NUM_CLIENTS,
        proximal_mu=FEDPROX_MU,
        on_fit_config_fn=fit_config,
        fit_metrics_aggregation_fn=weighted_average,
        evaluate_metrics_aggregation_fn=weighted_average,
    )

    print("Starting central Flower server")
    print(
        f"Demo settings: clients={NUM_CLIENTS}, rounds={NUM_ROUNDS}, "
        f"local_epochs={LOCAL_EPOCHS}, FedProx mu={FEDPROX_MU}"
    )
    fl.server.start_server(
        server_address=SERVER_ADDRESS,
        config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
        strategy=strategy,
    )
    save_model(strategy)
