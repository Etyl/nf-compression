import torch
import yaml
import matplotlib.pyplot as plt
import argparse
import pathlib
from datetime import datetime
import os
import json
import numpy as np

from gaussian import GaussianSplattingCompressor

# Toroidal angle index of the phi slice to load
PHI = 0
# Spatial indices for the 2D velocity-space slice (None → center of grid)
X_IDX = None
Y_IDX = None


def main(output: str | None, device: str):
    config_files = pathlib.Path(__file__).parent / "config_files.yml"
    config_dir = pathlib.Path(__file__).parent / "configs"

    if output is None:
        output = pathlib.Path(".") / "outputs" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    else:
        output = pathlib.Path(output)
    os.makedirs(output, exist_ok=True)

    config_files = yaml.safe_load(open(config_files))
    data_dir = pathlib.Path(config_files["5d_phi_dir"])

    print("Loading 5D phi tensor...")
    X_5d = np.load(data_dir / f"dist_5d_phi{PHI}.npy")
    X_5d = torch.from_numpy(X_5d).to(torch.float32)
    # X_5d shape: (N_vpar, N_mu, N_x, N_y, ...)

    x_idx = X_5d.shape[2] // 2 if X_IDX is None else X_IDX
    y_idx = X_5d.shape[3] // 2 if Y_IDX is None else Y_IDX
    X_2d = X_5d[:, :, x_idx, y_idx]   # (N_vpar, N_mu)
    print(f"Using velocity-space slice at spatial position ({x_idx}, {y_idx}), shape={tuple(X_2d.shape)}")

    config = yaml.safe_load(open(config_dir / "gaussian_2d.yml"))
    config["device"] = device
    compressor = GaussianSplattingCompressor(config, X_2d.shape)

    curr_output = output / f"phi{PHI:03d}_x{x_idx}_y{y_idx}"
    os.makedirs(curr_output, exist_ok=True)

    _, eval_metrics = compressor.compress(X_2d, curr_output / "splats")
    print(f"Splatting compression: {eval_metrics['mse']:.6f} MSE, {eval_metrics['psnr']:.2f} PSNR")

    json.dump(eval_metrics, open(curr_output / "eval_metrics.json", "w"), indent=4)

    X_hat = compressor.reconstruct(X_2d.shape)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    im0 = axes[0].imshow(X_2d.cpu().numpy(), aspect="auto")
    axes[0].set_title("Original distribution")
    axes[0].set_xlabel("μ")
    axes[0].set_ylabel("v_par")
    plt.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(X_hat.cpu().numpy(), aspect="auto")
    axes[1].set_title(f"Splatting reconstruction (K={config['n_gaussians']})")
    axes[1].set_xlabel("μ")
    axes[1].set_ylabel("v_par")
    plt.colorbar(im1, ax=axes[1])

    plt.tight_layout()
    plt.savefig(curr_output / "reconstruction.png", dpi=150)
    plt.close()
    print(f"Results saved to {curr_output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compress a 2D velocity-space slice using a GMM.")
    parser.add_argument("--output", type=str, default=None, help="Path to save results.")
    parser.add_argument("--device", type=str, default="cuda", help="Device (unused, kept for consistency).")
    args = parser.parse_args()
    main(args.output, args.device)
