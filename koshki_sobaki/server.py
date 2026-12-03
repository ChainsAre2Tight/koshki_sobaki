import flwr as fl
import torch
import numpy as np
from flwr.common import parameters_to_ndarrays

class SaveModelStrategy(fl.server.strategy.FedAvg):
    def aggregate_fit(self, server_round, results, failures):
        aggregated = super().aggregate_fit(server_round, results, failures)
        if aggregated[0] is not None:
            ndarrays = parameters_to_ndarrays(aggregated[0])
            torch.save(ndarrays, f"global_model_round_{server_round}.pt")
        return aggregated

if __name__ == "__main__":
    strategy = SaveModelStrategy(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=2,
        min_evaluate_clients=2,
        min_available_clients=2,
    )
    fl.server.start_server(
        server_address="0.0.0.0:8088",
        config=fl.server.ServerConfig(num_rounds=10),
        strategy=strategy,
    )