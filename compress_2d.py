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

    #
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
        density_eval = torch.from_numpy(f["density"][-1]).to(torch.float32)
        potential_eval = torch.from_numpy(f["potential"][-1]).to(torch.float32)

    with h5py.File(simulation_dir_final / "simulation_fields.h5", "r") as f:
        density_final = torch.from_numpy(f["density"][-1]).to(torch.float32)
        potential_final = torch.from_numpy(f["potential"][-1]).to(torch.float32)

    # Plot side by side the original and reconstructed density and potential
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes[0, 0].imshow(density_final.cpu().numpy())
    axes[0, 0].set_title("Original Density")
    axes[0, 0].axis("off")
    axes[0, 1].imshow(density_eval.cpu().numpy())
    axes[0, 1].set_title("Reconstructed Density")
    axes[0, 1].axis("off")
    axes[1, 0].imshow(potential_final.cpu().numpy())
    axes[1, 0].set_title("Original Potential")
    axes[1, 0].axis("off")
    axes[1, 1].imshow(potential_eval.cpu().numpy())
    axes[1, 1].set_title("Reconstructed Potential")
    axes[1, 1].axis("off")
    plt.tight_layout()
    plt.savefig(output_dir / "evaluation.png")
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
    else:
        raise ValueError(f"Unknown compression method: {method}")


def main(output: str | None, device: str):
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

    config = yaml.safe_load(open(config_dir / "nf_2d.yml"))

    density_rec = compress_tensor(X_density, "nf", config, output / "nf_density")
    potential_rec = compress_tensor(X_potential, "nf", config, output / "nf_potential")

    metrics = {
        "density_mse": ((density_rec - X_density)**2).mean().item(),
        "potential_mse": ((potential_rec - X_potential)**2).mean().item(),
    }
    metrics["density_psnr"] = 10 * torch.log10(X_density.abs().max()**2 / metrics["density_mse"]).item()
    metrics["potential_psnr"] = 10 * torch.log10(X_potential.abs().max()**2 / metrics["potential_mse"]).item()
    json.dump(metrics, open(output / "compression_metrics.json", "w"), indent=4)

    eval_tokam(simulation_init, simulation_final, output / "evaluation", density_rec, potential_rec)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compress a tensor using a neural network."
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Path to save the compressed model."
    )
    parser.add_argument("--device", type=str, default="cuda", help="Device to use.")

    args = parser.parse_args()
    main(args.output, args.device)
