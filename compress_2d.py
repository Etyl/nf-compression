import torch
from torch import Tensor
import yaml
import matplotlib.pyplot as plt
import argparse
import pathlib
import h5py
from datetime import datetime
import os

from nf import NFCompressor
from modules.utils import save_metrics


TIMESTEP = 500

def load_tensor(path: pathlib.Path) -> Tensor:
    with h5py.File(path, "r") as f:
        return torch.from_numpy(f["density"][:]).to(torch.float32)


def main(output: str | None, device: str):
    config_files = pathlib.Path(__file__).parent / "config_files.yml"
    config_dir = pathlib.Path(__file__).parent / "configs"

    if output is None:
        output = pathlib.Path(".") / "outputs" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    else:
        output = pathlib.Path(output)
    os.makedirs(output, exist_ok=True)
    config_files = yaml.safe_load(open(config_files))

    file_path = pathlib.Path(config_files["2d_dir"]) / "data_TOKAM_run_00.h5"

    X = load_tensor(file_path)
    X = X[1500]
    X = X.to(device, torch.float32)
    min_val = X.min().item()
    X = X - min_val
    scale = X.abs().max().item()
    X = X / scale

    config = yaml.safe_load(open(config_dir / "nf_2d.yml"))
    config["scale"] = scale
    config["min_val"] = min_val
    compressor_nf = NFCompressor(config, X.shape)

    curr_output = output / f"timestep{TIMESTEP}"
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
