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

from nf import NFCompressor
from wavelet import WaveletCompressor


MU = 30
N = 0

def get_files(file_config: dict, mu: int, n: int) -> list[pathlib.Path]:
    dir_path = pathlib.Path(file_config["5d_dir"])
    dir_path = dir_path / f"mu{mu:03d}"
    files = sorted(dir_path.glob("*.h5"))
    files = list(filter(lambda x: f"n{n}" in x.stem, files))
    return files


def load_tensor(path: pathlib.Path) -> Tensor:
    with h5py.File(path, "r") as f:
        return torch.from_numpy(f["values"][:]).to(torch.float32)


def reconstruct_tensor(tensors: list[Tensor]) -> Tensor:
    assert len(tensors) == 4, "Expected 4 tensors for 2x2 stitching"
    row1 = torch.cat([tensors[2], tensors[3]], dim=-1)
    row2 = torch.cat([tensors[0], tensors[1]], dim=-1)
    return torch.cat([row1, row2], dim=-2)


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

    file_list = get_files(config_files, mu=MU, n=N)

    print("Loading tensors...")
    tensors = [load_tensor(path) for path in file_list]
    print("Processing files...")
    X = reconstruct_tensor(tensors).to(device, torch.float32)
    scale = X.abs().max().item()
    X = X / scale

    config = yaml.safe_load(open(config_dir / "nf_5d.yml"))
    config["scale"] = scale
    compressor_nf = NFCompressor(config, X.shape)

    config = yaml.safe_load(open(config_dir / "wavelet.yml"))
    config["scale"] = scale
    compressor_wavelet = WaveletCompressor(config)

    curr_output = output / f"mu{MU:03d}_n{N}"
    os.makedirs(curr_output, exist_ok=True)

    # wavelet_metrics, wavelet_metrics_eval = compressor_wavelet.compress(X, curr_output / "wavelet")
    # save_metrics(wavelet_metrics, wavelet_metrics_eval, curr_output / "wavelet")
    # print(f"Wavelet compression: {wavelet_metrics_eval['mse']:.6f} MSE, {wavelet_metrics_eval['psnr']:.2f} PSNR")

    nf_metrics, nf_metrics_eval = compressor_nf.compress(X, curr_output / "nf")
    save_metrics(nf_metrics, nf_metrics_eval, curr_output / "nf")
    print(f"NF compression: {nf_metrics_eval['mse'][-1]:.6f} MSE, {nf_metrics_eval['psnr'][-1]:.2f} PSNR")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compress a tensor using a neural network.")
    parser.add_argument("--output", type=str, default=None, help="Path to save the compressed model.")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use.")

    args = parser.parse_args()
    main(args.output, args.device)
