import sys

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
import shutil
import subprocess

from nf import NFCompressor
from wavelet import WaveletCompressor


def eval_tokam(
    simulation_dir_init: pathlib.Path,
    simulation_dir_final: pathlib.Path,
    output_dir: pathlib.Path,
    density_rec: Tensor,
    potential_rec: Tensor,
):
    temp_dir = output_dir.parent / (str(output_dir.stem) + "_temp")
    temp_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(
        simulation_dir_init / "simulation_fields.h5",
        temp_dir / "simulation_fields.h5"
    )

    with h5py.File(temp_dir / "simulation_fields.h5", "a") as f:
        del f["density"]
        del f["potential"]
        f.create_dataset("density", data=density_rec.cpu().numpy()[None, :, :])
        f.create_dataset("potential", data=potential_rec.cpu().numpy()[None, :, :])

        last_time = f["time"][-1]
        del f["time"]
        f.create_dataset("time", data=[last_time])

    # Load simulation config
    input_config = yaml.safe_load(open(pathlib.Path(__file__).parent / "configs" / "input_SOL_interchange_driftwave.yaml"))
    input_config["initial_condition"]["load_init_fields"] = True
    input_config["initial_condition"]["load_init_path"] = str(temp_dir)
    yaml.safe_dump(input_config, open(temp_dir / "input.yaml", "w"))

    # Run the evaluation script
    subprocess.run(
        [
            sys.executable,
            "./external/tokam2d/main.py",
            "--input", str(temp_dir / "input.yaml"),
            "--output", str(output_dir),
        ],
        check=True,
    )
    shutil.rmtree(temp_dir)

    with h5py.File(output_dir / "simulation_fields.h5", "r") as f:
        density_eval = torch.from_numpy(f["density"][:]).to(torch.float32)
        potential_eval = torch.from_numpy(f["potential"][:]).to(torch.float32)

    with h5py.File(simulation_dir_final / "simulation_fields.h5", "r") as f:
        density_final = torch.from_numpy(f["density"][:]).to(torch.float32)
        potential_final = torch.from_numpy(f["potential"][:]).to(torch.float32)

    # Plot side by side the original and reconstructed density and potential
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes[0, 0].imshow(density_final[-1].cpu().numpy())
    axes[0, 0].set_title("Final Density (GT)")
    axes[0, 0].axis("off")
    axes[0, 1].imshow(density_eval[-1].cpu().numpy())
    axes[0, 1].set_title("Final Density (Reconstructed)")
    axes[0, 1].axis("off")
    axes[1, 0].imshow(potential_final[-1].cpu().numpy())
    axes[1, 0].set_title("Final Potential (GT)")
    axes[1, 0].axis("off")
    axes[1, 1].imshow(potential_eval[-1].cpu().numpy())
    axes[1, 1].set_title("Final Potential (Reconstructed)")
    axes[1, 1].axis("off")
    plt.tight_layout()
    plt.savefig(output_dir.parent / "evaluation_final.png")
    plt.close()

    metrics = {
        "density_mse": ((density_eval - density_final) ** 2).mean(dim=(1, 2)),
        "potential_mse": ((potential_eval - potential_final) ** 2).mean(dim=(1, 2)),
    }

    # per-sample max (match MSE shape: [B])
    density_max = density_final.abs().flatten(1).max(dim=1).values
    potential_max = potential_final.abs().flatten(1).max(dim=1).values

    eps = 1e-12
    metrics["density_psnr"] = 10 * torch.log10(
        (density_max ** 2) / metrics["density_mse"].clamp_min(eps)
    )

    metrics["potential_psnr"] = 10 * torch.log10(
        (potential_max ** 2) / metrics["potential_mse"].clamp_min(eps)
    )
    metrics = {k: v.tolist() for k, v in metrics.items()}

    min_val_density = max(metrics["density_psnr"][-200:])
    min_val_potential = max(metrics["potential_psnr"][-200:])
    metrics["aoe_density"] = sum([x for x in metrics["density_psnr"] if x > min_val_density])
    metrics["aoe_potential"] = sum([x for x in metrics["potential_psnr"] if x > min_val_potential])

    json.dump(metrics, open(output_dir.parent / "final_metrics.json", "w"), indent=4)

    plt.figure()
    plt.plot(metrics["density_psnr"], label="Density PSNR")
    plt.plot(metrics["potential_psnr"], label="Potential PSNR")
    plt.xlabel("Evaluation step")
    plt.ylabel("PSNR (dB)")
    plt.legend()
    plt.savefig(output_dir.parent / "simulation_metrics.svg")
    plt.close()


def load_tensor(path: pathlib.Path) -> tuple[Tensor, Tensor]:
    with h5py.File(path, "r") as f:
        return (
            torch.from_numpy(f["density"][-1]).to(torch.float32),
            torch.from_numpy(f["potential"][-1]).to(torch.float32)
        )


def compress_tensor(X: Tensor, method: str, config: dict, output_dir: pathlib.Path) -> Tensor:
    if method == "nf":
        compressor = NFCompressor(config, X.shape)
        compressor.compress(X, output_dir)
        return compressor.reconstruct(X.shape)
    elif method == "wavelet":
        compressor = WaveletCompressor(config)
        compressor.compress(X, output_dir)
        return compressor.reconstruct(X.shape)
    elif method == "noise":
        os.makedirs(output_dir / "noise", exist_ok=True)
        yaml.safe_dump(config, open(output_dir / "noise" / "config.yml", "w"))
        return X + config["noise_level"] * torch.randn_like(X)
    else:
        raise ValueError(f"Unknown compression method: {method}")


def main(method: str, output: str | None, device: str):
    config_files = pathlib.Path(__file__).parent / "config_files.yml"
    config_dir = pathlib.Path(__file__).parent / "configs"

    if output is None:
        output = (
            pathlib.Path(".") / "outputs" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        )
    else:
        output = pathlib.Path(output)
    os.makedirs(output, exist_ok=True)
    config_files = yaml.safe_load(open(config_files))

    simulation_init = pathlib.Path(config_files["tokam_init"])
    simulation_final = pathlib.Path(config_files["tokam_final"])
    file_path = simulation_init / "simulation_fields.h5"

    X_density, X_potential = load_tensor(file_path)
    X_density = X_density.to(device, torch.float32)
    X_potential = X_potential.to(device, torch.float32)

    if method == "nf":
        config = yaml.safe_load(open(config_dir / "nf_2d.yml"))
    elif method == "wavelet":
        config = yaml.safe_load(open(config_dir / "wavelet.yml"))
    elif method == "noise":
        config = {
            "noise_level": 1e-4
        }

    density_rec = compress_tensor(X_density, method, config, output / f"{method}_density")
    potential_rec = compress_tensor(X_potential, method, config, output / f"{method}_potential")

    # Plot side by side the original and reconstructed density and potential
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes[0, 0].imshow(X_density.cpu().numpy())
    axes[0, 0].set_title("Initial Density (GT)")
    axes[0, 0].axis("off")
    axes[0, 1].imshow(density_rec.cpu().numpy())
    axes[0, 1].set_title("Initial Density (Reconstructed)")
    axes[0, 1].axis("off")
    axes[1, 0].imshow(X_potential.cpu().numpy())
    axes[1, 0].set_title("Initial Potential (GT)")
    axes[1, 0].axis("off")
    axes[1, 1].imshow(potential_rec.cpu().numpy())
    axes[1, 1].set_title("Initial Potential (Reconstructed)")
    axes[1, 1].axis("off")
    plt.tight_layout()
    plt.savefig(output / "evaluation_initial.png")
    plt.close()

    metrics = {
        "density_mse": ((density_rec - X_density)**2).mean().item(),
        "potential_mse": ((potential_rec - X_potential)**2).mean().item(),
    }
    metrics["density_psnr"] = 10 * torch.log10(X_density.abs().max()**2 / metrics["density_mse"]).item()
    metrics["potential_psnr"] = 10 * torch.log10(X_potential.abs().max()**2 / metrics["potential_mse"]).item()
    json.dump(metrics, open(output / "initial_metrics.json", "w"), indent=4)

    eval_tokam(simulation_init, simulation_final, output / "evaluation", density_rec, potential_rec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compress a tensor using a neural network."
    )
    parser.add_argument(
        "-m", "--method", type=str, default="nf", help="Compression method to use."
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Path to save the compressed model."
    )
    parser.add_argument("-d", "--device", type=str, default="cuda", help="Device to use.")

    args = parser.parse_args()
    main(args.method, args.output, args.device)
