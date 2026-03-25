from collections import defaultdict
import torch
from torch import Tensor
from tqdm import tqdm
import time
import yaml
import matplotlib.pyplot as plt
import argparse
import pathlib
import numpy as np
import h5py
import datetime
import os
import json


def load_tensor(path_str: str) -> Tensor:
    path = pathlib.Path(path_str)
    if path.suffix == ".pt":
        return torch.load(path)
    elif path.suffix == ".npy":
        return torch.from_numpy(np.load(path))
    elif path.suffix == ".hdf5":
        with h5py.File(path, "r") as f:
            return torch.from_numpy(f["data"][:])
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")


def get_model(X: Tensor, config: dict) -> torch.nn.Module:
    hidden_dim = config["hidden_dim"]
    n_layers = config["n_layers"]
    activation = None
    if config["activation"] == "relu":
        activation = torch.nn.ReLU
    else:
        raise ValueError(f"Unsupported activation: {config['activation']}")
    model = torch.nn.ModuleList()
    model.append(torch.nn.Linear(X.dim(), hidden_dim))
    model.append(activation())
    for _ in range(n_layers - 1):
        model.append(torch.nn.Linear(hidden_dim, hidden_dim))
        model.append(activation())
    model.append(torch.nn.Linear(hidden_dim, 1))
    return model


def get_dataloader(X: Tensor, config: dict) -> torch.utils.data.DataLoader:
    batch_size = config["batch_size"]
    coords = torch.stack(torch.meshgrid(*[torch.arange(s) for s in X.shape], indexing="ij"), dim=-1).reshape(-1, X.dim())
    target = X.flatten()
    dataset = torch.utils.data.TensorDataset(coords, target)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return dataloader


def compress(X: Tensor, model: torch.nn.Module, config: dict) -> torch.nn.Module:
    optim = torch.optim.Adam(model.parameters(), lr=float(config["lr"]))
    criterion = torch.nn.MSELoss()
    dataloader = get_dataloader(X, config)
    metrics = defaultdict(list)
    n_epochs = config["n_epochs"]
    t0 = time.perf_counter()
    progress = tqdm(range(n_epochs), desc="Training", unit="epochs")
    for _ in progress:
        for coords, target in dataloader:
            optim.zero_grad()
            output = model(coords)
            loss = criterion(output, target)
            loss.backward()
            optim.step()
            metrics["mse"].append(loss.item())
            metrics["time"].append(time.perf_counter() - t0)
            progress.set_postfix({"mse": loss.item()})
    return model, metrics


def eval(X: Tensor, model: torch.nn.Module) -> dict:
    metrics = {}
    with torch.no_grad():
        coords = torch.stack(torch.meshgrid(*[torch.arange(s) for s in X.shape], indexing="ij"), dim=-1).reshape(-1, X.dim())
        output = model(coords).reshape(X.shape)
        metrics["mse"] = torch.mean((output - X) ** 2).item()
    return metrics


def main(config_file: str, X_path: str, output: str | None):
    if output is None:
        output = pathlib.Path(".") / "outputs" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    else:
        output = pathlib.Path(output)
    os.makedirs(output, exist_ok=True)
    config = yaml.safe_load(open(config_file))
    X = load_tensor(X_path).to(config["device"])
    model = get_model(X, config).to(config["device"])
    model, train_metrics = compress(X, model, config)
    eval_metrics = eval(X, model)
    print(f"Eval metrics:\n{eval_metrics}")
    plt.plot(train_metrics["time"], train_metrics["mse"])
    plt.xlabel("Time (s)")
    plt.ylabel("MSE")
    plt.title("Training MSE over time")
    plt.tight_layout()
    plt.savefig(output / "training_mse.png")
    torch.save(model.state_dict(), output / "model.pt")
    with open(output / "eval_metrics.json", "w") as f:
        json.dump(eval_metrics, f, indent=4)
    with open(output / "train_metrics.json", "w") as f:
        json.dump(train_metrics, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compress a tensor using a neural network.")
    parser.add_argument("--config", type=str, required=True, help="Path to the config file.")
    parser.add_argument("--X", type=str, required=True, help="Path to the tensor to compress.")
    parser.add_argument("--output", type=str, default=None, help="Path to save the compressed model.")
    args = parser.parse_args()
    main(args.config, args.X, args.output)