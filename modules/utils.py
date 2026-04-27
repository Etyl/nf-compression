import torch
from torch import Tensor
import json
import matplotlib.pyplot as plt
import pathlib


def get_coords(shape: tuple[int], predict_dims: list[int] = None) -> Tensor:
    if predict_dims is None:
        predict_dims = []
    input_shape = [shape[k] for k in range(len(shape)) if k not in predict_dims]
    coords = torch.cartesian_prod(*[2 * torch.arange(s).to(torch.float32) / s - 1 for s in input_shape])
    if coords.dim() == 1:
        coords = coords.unsqueeze(1)
    return coords


def get_input_shape(shape: tuple[int], predict_dims: list[int]) -> list[int]:
    return [shape[k] for k in range(len(shape)) if k not in predict_dims]


def get_target(X: Tensor, predict_dims: list[int]) -> Tensor:
    shape = X.shape
    input_dims = [k for k in range(len(shape)) if k not in predict_dims]
    X_target = X.permute(*(input_dims + predict_dims))
    output_dim = [shape[k] for k in predict_dims] if len(predict_dims) > 0 else [1]
    X_target = X_target.reshape(*([-1] + output_dim)).to(X)
    return X_target


def save_metrics(train_metrics: dict, eval_metrics: dict, output_dir: pathlib.Path):
    with open(output_dir / "eval_metrics.json", "w") as f:
        json.dump(eval_metrics, f, indent=4)
    with open(output_dir / "train_metrics.json", "w") as f:
        json.dump(train_metrics, f, indent=4)

    if "loss" in train_metrics:
        plt.figure()
        plt.plot(train_metrics["time"], train_metrics["loss"])
        plt.xlabel("Time (s)")
        plt.ylabel("Loss")
        plt.title("Training Loss over time")
        plt.yscale("log")
        plt.tight_layout()
        plt.savefig(output_dir / "training_loss.svg")
        plt.close()

    if "grad_norm" in train_metrics:
        plt.figure()
        plt.plot(train_metrics["grad_norm"])
        plt.xlabel("Step")
        plt.ylabel("Gradient Norm")
        plt.yscale("log")
        plt.tight_layout()
        plt.savefig(output_dir / "training_grad_norm.svg")
        plt.close()

    if isinstance(eval_metrics["mse"], list) and len(eval_metrics["mse"]) > 1:
        plt.figure()
        plt.figure()
        plt.plot(eval_metrics["mse"])
        plt.xlabel("Epoch")
        plt.ylabel("MSE")
        plt.title("Training MSE over epochs")
        plt.yscale("log")
        plt.tight_layout()
        plt.savefig(output_dir / "training_mse.png")
        plt.close()
