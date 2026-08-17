"""Flower client for one clinic."""

import os
import sys

import flwr as fl
import torch

from task import (
    FEDPROX_MU,
    LOCAL_EPOCHS,
    Net,
    get_parameters,
    load_data,
    set_parameters,
    test,
    train,
)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except AttributeError:
    pass

CENTRAL_SERVER_HOST = os.getenv("CENTRAL_SERVER_HOST", "127.0.0.1").strip()
FLOWER_SERVER_PORT = int(os.getenv("FLOWER_SERVER_PORT", "8080"))
SERVER_ADDRESS = os.getenv(
    "FLOWER_SERVER_ADDRESS",
    f"{CENTRAL_SERVER_HOST}:{FLOWER_SERVER_PORT}",
).strip()

class FlowerClient(fl.client.NumPyClient):
    def __init__(self) -> None:
        self.model = Net()
        self.trainloader, self.valloader, self.class_weights = load_data()

    def get_parameters(self, config):
        return get_parameters(self.model)

    def set_parameters(self, parameters) -> None:
        set_parameters(self.model, parameters)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        global_parameters = [parameter.detach().clone() for parameter in self.model.parameters()]

        # The server's FedProx strategy supplies proximal_mu. The fallback keeps
        # the client usable with a basic FedAvg server as well.
        mu = float(config.get("proximal_mu", FEDPROX_MU))
        epochs = int(config.get("local_epochs", LOCAL_EPOCHS))
        loss = train(
            self.model,
            self.trainloader,
            global_parameters,
            self.class_weights,
            epochs=epochs,
            mu=mu,
        )
        print(f"Local training complete | loss={loss:.4f} | epochs={epochs} | mu={mu}")
        return self.get_parameters({}), len(self.trainloader.dataset), {"train_loss": loss}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        loss, accuracy = test(self.model, self.valloader)
        print(f"Local validation | loss={loss:.4f} | accuracy={accuracy:.4f}")
        return loss, len(self.valloader.dataset), {"accuracy": accuracy}


if __name__ == "__main__":
    print(f"Connecting clinic to {SERVER_ADDRESS}")
    fl.client.start_client(
        server_address=SERVER_ADDRESS,
        client=FlowerClient().to_client(),
    )
