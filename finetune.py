import torch
from torch import Tensor
import yaml
import argparse
import pathlib
import h5py
from datetime import datetime
import os
import itertools
import matplotlib.pyplot as plt
import json

from nf import NFCompressor
from wavelet import WaveletCompressor


def get_files(file_config: dict) -> list[pathlib.Path]:
    dir_path = pathlib.Path(file_config["3d_dir"])
    files = sorted(dir_path.glob("*.h5"))
    return files


def load_tensor(path: pathlib.Path) -> Tensor:
    with h5py.File(path, "r") as f:
        return torch.from_numpy(f["Phi_3D"][:]).to(torch.float32)


def get_configs(config_grid: dict) -> list[dict]:
    fixed_dict = {}
    grid_dict = {}
    for k, v in config_grid.items():
        if isinstance(v, list):
            grid_dict[k] = v
        elif isinstance(v, dict):
            grid_dict[k] = get_configs(v)
        else:
            fixed_dict[k] = v

    grid_configs = []
    for values in itertools.product(*grid_dict.values()):
        config = fixed_dict.copy()
        config.update(dict(zip(grid_dict.keys(), values)))
        grid_configs.append(config)

    return grid_configs


def get_setup(type: str, device: str):
    config_files = pathlib.Path(__file__).parent / "config_files.yml"
    config_dir = pathlib.Path(__file__).parent / "configs"

    config_files = yaml.safe_load(open(config_files))

    file_list = get_files(config_files)
    X_path = file_list[0]
    X = load_tensor(X_path).to(device, torch.float32)[:-1,:-1,:]

    if type == "nf":
        grid_config = yaml.safe_load(open(config_dir / "nf_grid.yml"))
    elif type == "wavelet":
        grid_config = yaml.safe_load(open(config_dir / "wavelet_grid.yml"))
    configs = get_configs(grid_config)

    return X, configs


def nf_fintuning(output: pathlib.Path, device: str):
    X, configs = get_setup("nf", device)
    output = output / "nf"

    result = []

    for k, config in enumerate(configs):
        print(f"Running INR config: {k}/{len(configs)}")
        curr_output = output / f"nf_config_{k}"
        compressor_nf = NFCompressor(config, X.shape)

        os.makedirs(output, exist_ok=True)

        metrics, metrics_eval = compressor_nf.compress(X, curr_output)
        print(f"NF compression: {metrics_eval['mse'][-1]:.6f} MSE, {metrics_eval['psnr'][-1]:.2f} PSNR")

        model_size = os.path.getsize(curr_output / "weights.npz") / 1024
        psnr = metrics_eval["psnr"][-1]
        result.append({
            "config_id": k,
            "psnr": psnr,
            "model_size": model_size,
        })

    # Save results
    with open(output / "results.json", "w") as f:
        json.dump(result, f, indent=4)
    return result


def wavelet_fintuning(output: pathlib.Path):
    X, configs = get_setup("wavelet", "cpu")
    output = output / "wavelet"

    result = []

    for k, config in enumerate(configs):
        print(f"Running wavelet config: {k}/{len(configs)}")
        curr_output = output / f"wavelet_config_{k}"
        compressor = WaveletCompressor(config)

        os.makedirs(output, exist_ok=True)

        metrics, metrics_eval = compressor.compress(X, curr_output)
        print(f"Wavelet compression: {metrics_eval['mse']:.6f} MSE, {metrics_eval['psnr']:.2f} PSNR")

        model_size = os.path.getsize(curr_output / "coeffs.npz") / 1024
        psnr = metrics_eval["psnr"]
        result.append({
            "config_id": k,
            "psnr": psnr,
            "model_size": model_size,
        })

    # Save results
    with open(output / "results.json", "w") as f:
        json.dump(result, f, indent=4)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compress a tensor using a neural network.")
    parser.add_argument("--output", type=str, default=None, help="Path to save the compressed model.")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use.")

    args = parser.parse_args()
    output = args.output
    if output is None:
        output = pathlib.Path(".") / "outputs" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    else:
        output = pathlib.Path(output)
    os.makedirs(output, exist_ok=True)

    result_wavelet = wavelet_fintuning(output)
    result_nf = nf_fintuning(output, args.device)

    # Plot Pareto frontier
    plt.figure()

    psnr_values = [r["psnr"] for r in result_wavelet]
    model_sizes = [r["model_size"] for r in result_wavelet]
    plt.scatter(model_sizes, psnr_values, label="Wavelet", marker="s")

    psnr_values = [r["psnr"] for r in result_nf]
    model_sizes = [r["model_size"] for r in result_nf]
    plt.scatter(model_sizes, psnr_values, label="INR", marker="o")

    plt.xlabel("Model Size (KB)")
    plt.ylabel("PSNR (dB)")
    plt.legend()
    plt.loglog()

    plt.tight_layout()
    plt.savefig(output / "pareto_frontier.png")
    plt.close()