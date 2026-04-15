import torch
from torch import Tensor
import yaml
import matplotlib.pyplot as plt
import argparse
import pathlib
import h5py
from datetime import datetime
import os
import json
from PIL import Image
import numpy as np

from nf import NFCompressor

TIMESTEP = 500

def load_tensor(path: pathlib.Path) -> Tensor:
    with h5py.File(path, "r") as f:
        return torch.from_numpy(f["density"][:]).to(torch.float32)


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


def main(output: str | None, device: str):
    config_files = pathlib.Path(__file__).parent / "config_files.yml"
    config_dir = pathlib.Path(__file__).parent / "configs"

    if output is None:
        output = pathlib.Path(".") / "outputs" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    else:
        output = pathlib.Path(output)
    os.makedirs(output, exist_ok=True)
    config_files = yaml.safe_load(open(config_files))

    file_path = pathlib.Path(__file__).parent / "data" / "image.png"

    image = Image.open(file_path)
    X = np.array(image)[:,:,:3]
    X = torch.from_numpy(X).to(device, torch.float32)
    min_val = X.min().item()
    X = X - min_val
    scale = X.abs().max().item()
    X = X / scale

    config = yaml.safe_load(open(config_dir / "nf_img.yml"))
    config["scale"] = scale
    config["min_val"] = min_val
    compressor_nf = NFCompressor(config, X.shape)

    curr_output = output / file_path.stem
    os.makedirs(curr_output, exist_ok=True)

    nf_metrics, nf_metrics_eval = compressor_nf.compress(X, curr_output / "nf")
    save_metrics(nf_metrics, nf_metrics_eval, curr_output / "nf")
    print(f"NF compression: {nf_metrics_eval['mse'][-1]:.6f} MSE, {nf_metrics_eval['psnr'][-1]:.2f} PSNR")

    X_hat = compressor_nf.reconstruct(X.shape)

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(X.cpu().numpy(), cmap="viridis")
    plt.title("Original Tensor")
    plt.colorbar()
    plt.subplot(1, 2, 2)
    plt.imshow(X_hat.cpu().numpy(), cmap="viridis")
    plt.title("Reconstructed Tensor")
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(curr_output / "reconstruction.png")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compress a tensor using a neural network.")
    parser.add_argument("--output", type=str, default=None, help="Path to save the compressed model.")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use.")

    args = parser.parse_args()
    main(args.output, args.device)
