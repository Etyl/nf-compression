import torch
import yaml
import matplotlib.pyplot as plt
import argparse
import pathlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import os
import json
import numpy as np

from gaussian import GaussianSplattingCompressor, make_progress
from moments import eval_moments

# Toroidal angle index of the phi slice to load
PHI = 0
# Spatial index for the fixed y dimension (None → center of grid)
Y_IDX = 0
# Number of successive x slices to compress, centered around the middle of the x grid
N_X_SLICES = 512
N_Y_SLICES = 256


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

    # Shape inference without stacking a full batch
    spatial_shape = (X_5d.shape[0], X_5d.shape[1])  # (N_vpar, N_mu) per slice
    compressor = GaussianSplattingCompressor(config, spatial_shape)
    all_metrics = {}
    all_gaussians = {"mu": [], "scale": [], "c": []}
    N_vpar, N_mu = X_5d.shape[0], X_5d.shape[1]
    X_rec_full = torch.zeros(N_vpar, N_mu, N_X_SLICES, len(y_indices))
    print(f"\n=== Fitting {N_X_SLICES} slices in parallel, per-slice shape={spatial_shape} ===")

    def _stack_y(y_idx: int) -> torch.Tensor:
        return X_5d[:, :, :N_X_SLICES, y_idx].permute(2, 0, 1).contiguous()

    with ThreadPoolExecutor(max_workers=1) as pool, make_progress() as progress:
        main_task = progress.add_task("Y slices", total=len(y_indices))
        future = pool.submit(_stack_y, y_indices[0])
        for y_loop_idx, y_idx in enumerate(y_indices):
            X_batch = future.result()
            # Prefetch next batch while GPU fits current one
            if y_loop_idx + 1 < len(y_indices):
                future = pool.submit(_stack_y, y_indices[y_loop_idx + 1])

            slice_dirs = [output / f"phi{PHI:03d}_x{x_idx}_y{y_idx}" for x_idx in x_indices]
            splat_dirs = [d / "splats" for d in slice_dirs]

            _, eval_metrics_list = compressor.compress(X_batch, splat_dirs, progress=progress)
            X_hat_batch = compressor.reconstruct(spatial_shape)   # (B, N_vpar, N_mu)
            X_rec_full[:, :, :, y_loop_idx] = X_hat_batch.permute(1, 2, 0).cpu()

            all_gaussians["mu"].append(compressor.model.mu.detach().cpu().numpy())
            all_gaussians["scale"].append(compressor.model.scale.detach().cpu().numpy())
            all_gaussians["c"].append(compressor.model.c.detach().cpu().numpy())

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

            progress.advance(main_task)


    json.dump(all_metrics, open(output / "all_eval_metrics.json", "w"), indent=4)

    X_orig = X_5d[:, :, x_indices][:, :, :, y_indices]
    global_mse = torch.mean((X_orig - X_rec_full) ** 2).item()
    peak = X_orig.abs().max().item()
    global_psnr = 10.0 * np.log10(peak ** 2 / global_mse) if global_mse > 0 else float("inf")

    moment_metrics = eval_moments(X_orig, X_rec_full, output)

    global_metrics = {"mse": global_mse, "psnr": global_psnr, **moment_metrics}
    print("\nGlobal metrics:")
    for k, v in global_metrics.items():
        print(f"  {k}: {v:.6g}")
    json.dump(global_metrics, open(output / "global_metrics.json", "w"), indent=4)

    params = {k: np.stack(v, axis=1) for k, v in all_gaussians.items()}
    np.savez_compressed(output / "gaussians.npz", **params)

    if config.get("plot_param_maps", False):
        maps_dir = output / "param_maps"
        os.makedirs(maps_dir, exist_ok=True)
        for name, arr in params.items():
            K = arr.shape[2]
            n_comp = arr.shape[3] if arr.ndim == 4 else 1
            for b in range(K):
                for p in range(n_comp):
                    m = arr[:, :, b, p] if arr.ndim == 4 else arr[:, :, b]
                    _, ax = plt.subplots()
                    im = ax.imshow(m.T, aspect="auto", origin="lower")
                    ax.set_xlabel("x")
                    ax.set_ylabel("y")
                    suffix = f"_p{p}" if arr.ndim == 4 else ""
                    ax.set_title(f"{name}[:,:,{b}{',' + str(p) if arr.ndim == 4 else ''}]")
                    plt.colorbar(im, ax=ax)
                    plt.tight_layout()
                    plt.savefig(maps_dir / f"{name}_b{b:03d}{suffix}.png", dpi=100)
                    plt.close()

    print(f"\nAll {N_X_SLICES} slices done. Aggregate metrics in {output / 'all_eval_metrics.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compress a 2D velocity-space slice using a GMM.")
    parser.add_argument("--output", type=str, default=None, help="Path to save results.")
    parser.add_argument("--device", type=str, default="cuda", help="Device (unused, kept for consistency).")
    args = parser.parse_args()
    main(args.output, args.device)
