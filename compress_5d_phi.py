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
import numpy as np

from nf import NFCompressor
from wavelet import WaveletCompressor

PHI = 0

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


def plot_moment(X: Tensor, X_rec: Tensor, output_dir: pathlib.Path, name: str):
    assert X.dim() == 2
    fig, axes = plt.subplots(1, 2)
    axes[0].imshow(X.detach().cpu().numpy())
    axes[1].imshow(X_rec.detach().cpu().numpy())
    axes[0].set_title("Original")
    axes[1].set_title("Reconstructed")
    axes[0].axis("off")
    axes[1].axis("off")
    plt.colorbar(axes[0].images[0], ax=axes[0])
    plt.colorbar(axes[1].images[0], ax=axes[1])
    plt.tight_layout()
    low_name = name.lower().replace(" ", "_")
    fig.savefig(output_dir / f"{low_name}.png")


@torch.no_grad()
def get_moment(X: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    density = X.sum(dim=(0, 1))
    v_par = torch.linspace(-4, 4, X.shape[0], device=X.device)
    mu = torch.linspace(0, 8, X.shape[1], device=X.device)

    velocity = X * v_par[:, None, None, None]
    velocity = velocity.sum(dim=(0, 1)) / density

    diff2 = (velocity - v_par[:, None, None, None])**2
    temperature = (X * diff2).sum(dim=(0, 1)) / density

    return density, velocity, temperature


def eval_moments(X: Tensor, X_rec: Tensor, output_dir: pathlib.Path):
    assert X.shape == X_rec.shape, f"Found shape mismatch, {X.shape} and {X_rec.shape}"

    print("X_rec mes:", torch.mean((X - X_rec)**2).item())

    density, velocity, temperature = get_moment(X)
    density_rec, velocity_rec, temperature_rec = get_moment(X_rec)

    plot_moment(density, density_rec, output_dir, "Density")
    plot_moment(velocity, velocity_rec, output_dir, "Velocity")
    plot_moment(temperature, temperature_rec, output_dir, "Temperature")

    mse_density = torch.mean((density - density_rec)**2).item()
    mse_velocity = torch.mean((velocity - velocity_rec)**2).item()
    mse_temperature = torch.mean((temperature - temperature_rec)**2).item()

    psnr_density = 10 * torch.log10(density.max()**2 / mse_density).item()
    psnr_velocity = 10 * torch.log10(velocity.max()**2 / mse_velocity).item()
    psnr_temperature = 10 * torch.log10(temperature.max()**2 / mse_temperature).item()

    logs = dict(
        mse_density=mse_density,
        mse_velocity=mse_velocity,
        mse_temperature=mse_temperature,
        psnr_density=psnr_density,
        psnr_velocity=psnr_velocity,
        psnr_temperature=psnr_temperature,
    )

    return logs


def main(output: str | None, device: str):
    config_files = pathlib.Path(__file__).parent / "config_files.yml"
    config_dir = pathlib.Path(__file__).parent / "configs"

    if output is None:
        output = pathlib.Path(".") / "outputs" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    else:
        output = pathlib.Path(output)
    os.makedirs(output, exist_ok=True)
    config_files = yaml.safe_load(open(config_files))

    print("Loading tensor...")
    data_dir = pathlib.Path(config_files["5d_phi_dir"])
    X = np.load(data_dir / f"dist_5d_phi{PHI}.npy")
    X = torch.from_numpy(X).to(device, torch.float32)
    scale = X.abs().max().item()
    X = X / scale

    config = yaml.safe_load(open(config_dir / "nf_5d.yml"))
    config["scale"] = scale
    compressor_nf = NFCompressor(config, X.shape)

    config = yaml.safe_load(open(config_dir / "wavelet.yml"))
    config["scale"] = scale
    compressor_wavelet = WaveletCompressor(config)

    curr_output = output / f"phi{PHI:03d}"
    os.makedirs(curr_output, exist_ok=True)

    wavelet_metrics_train, wavelet_metrics_eval = compressor_wavelet.compress(X, curr_output / "wavelet")
    X_rec = compressor_wavelet.reconstruct(X.shape).to(X)
    moment_metrics = eval_moments(X, X_rec, curr_output / "wavelet")
    wavelet_metrics = {**wavelet_metrics_eval, **moment_metrics}
    save_metrics(wavelet_metrics, wavelet_metrics_eval, curr_output / "wavelet")
    print(f"Wavelet compression: {wavelet_metrics_eval['mse']:.6f} MSE, {wavelet_metrics_eval['psnr']:.2f} PSNR")

    # nf_metrics_train, nf_metrics_eval = compressor_nf.compress(X, curr_output / "nf")
    # X_rec = compressor_nf.reconstruct(X.shape).to(X)
    # moment_metrics = eval_moments(X, X_rec, curr_output / "nf")
    # nf_metrics = {**nf_metrics_eval, **moment_metrics}
    # save_metrics(nf_metrics_train, nf_metrics, curr_output / "nf")
    # print(f"NF compression: {nf_metrics_eval['mse'][-1]:.6f} MSE, {nf_metrics_eval['psnr'][-1]:.2f} PSNR")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compress a tensor using a neural network.")
    parser.add_argument("--output", type=str, default=None, help="Path to save the compressed model.")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use.")

    args = parser.parse_args()
    main(args.output, args.device)
