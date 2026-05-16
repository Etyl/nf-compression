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
# Spatial index for the fixed y dimension (None → center of grid)
Y_IDX = 0
# Number of successive x slices to compress, centered around the middle of the x grid
N_X_SLICES = 512
N_Y_SLICES = 8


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

    y_indices = list(range(X_5d.shape[3] // 2 if Y_IDX is None else Y_IDX + N_Y_SLICES))
    x_indices = list(range(N_X_SLICES))
    print(f"Compressing {N_X_SLICES} slices")

    config = yaml.safe_load(open(config_dir / "gaussian_2d.yml"))
    config["device"] = device

    X_batch = torch.stack([X_5d[:, :, x_idx, y_indices[0]] for x_idx in x_indices], dim=0)
    spatial_shape = tuple(X_batch.shape[1:])
    compressor = GaussianSplattingCompressor(config, spatial_shape)
    all_metrics = {}

    for y_idx in y_indices:
        # Stack all x slices into a single (B, N_vpar, N_mu) batch and fit in one fused pass.
        X_batch = torch.stack([X_5d[:, :, x_idx, y_idx] for x_idx in x_indices], dim=0)
        spatial_shape = tuple(X_batch.shape[1:])
        print(f"\n=== Fitting {N_X_SLICES} slices in parallel, batch shape={tuple(X_batch.shape)} ===")

        slice_dirs = [output / f"phi{PHI:03d}_x{x_idx}_y{y_idx}" for x_idx in x_indices]
        splat_dirs = [d / "splats" for d in slice_dirs]

        _, eval_metrics_list = compressor.compress(X_batch, splat_dirs)
        X_hat_batch = compressor.reconstruct(spatial_shape)   # (B, N_vpar, N_mu)

        # Override n_iters after first fitting
        compressor.config["n_iters"] = 1500

        for b, x_idx in enumerate(x_indices):
            curr_output = slice_dirs[b]
            eval_metrics = eval_metrics_list[b]
            all_metrics[f"x{x_idx}_y{y_idx}"] = eval_metrics

            if not config.get("save_slice_info", False):
                continue

            os.makedirs(curr_output, exist_ok=True)
            json.dump(eval_metrics, open(curr_output / "eval_metrics.json", "w"), indent=4)

            X_2d = X_batch[b]
            X_hat = X_hat_batch[b]

            _, axes = plt.subplots(1, 2, figsize=(10, 4))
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

        json.dump(all_metrics, open(output / "all_eval_metrics.json", "w"), indent=4)
        print(f"\nAll {N_X_SLICES} slices done. Aggregate metrics in {output / 'all_eval_metrics.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compress a 2D velocity-space slice using a GMM.")
    parser.add_argument("--output", type=str, default=None, help="Path to save results.")
    parser.add_argument("--device", type=str, default="cuda", help="Device (unused, kept for consistency).")
    args = parser.parse_args()
    main(args.output, args.device)
