"""Post-compress the saved gaussian parameter arrays (mu, scale, c) of a previous
gaussian-splatting run with a wavelet transform, then re-evaluate global error
and moment metrics against the original 5D data.

Mirrors the iteration/normalisation scheme of compress_dist.py so the rebuilt
slices line up with the reference distribution."""

import argparse
import json
import os
import pathlib

import numpy as np
import torch
import yaml

from gaussian import GaussianSplats2D
from moments import eval_moments
from wavelet import WaveletCompressor, _iter_tensors, _map_tensors

# Must mirror compress_dist.py for the rebuilt slices to align with the data.
PHI = 0
Y_IDX = 0
N_X_SLICES = 512
N_Y_SLICES = 256


def _wavelet_compress_params(
    params: dict[str, np.ndarray], ratio: float, output_dir: pathlib.Path
) -> dict[str, dict]:
    """Compress each parameter array in place; saves all coefficients into a
    single coeffs.npz under output_dir (keyed `<param>_<i>`). Returns per-array
    metrics."""
    compressor = WaveletCompressor({
        "wavelet": "db2",
        "mode": "periodic",
        "compression_ratio": ratio,
    })
    metrics_all: dict[str, dict] = {}
    flat_arrays: dict[str, np.ndarray] = {}
    for name, arr in params.items():
        print(f"\nWavelet-compressing {name} (shape={arr.shape}, ratio={ratio})")
        X_t = torch.from_numpy(arr).to(torch.float32)
        coeffs = compressor._decompose(X_t)
        coeffs_thresh = compressor._threshold_coeffs(coeffs)
        coeffs_fp16 = _map_tensors(coeffs_thresh, lambda t: t.to(torch.float16))
        for i, t in enumerate(_iter_tensors(coeffs_fp16)):
            flat_arrays[f"{name}_{i}"] = t.cpu().numpy()
        coeffs_fp32 = _map_tensors(coeffs_fp16, lambda t: t.to(torch.float32))
        X_hat = compressor._reconstruct(coeffs_fp32, X_t.dim())
        params[name] = X_hat.detach().cpu().numpy().astype(arr.dtype)
        mse = float(((X_t - X_hat) ** 2).mean().item())
        peak = float(X_t.abs().max().item())
        metrics_all[name] = {
            "mse": mse,
            "psnr": float(10.0 * np.log10(peak ** 2 / mse)) if mse > 0 else float("inf"),
            "n_coeffs": sum(t.numel() for t in _iter_tensors(coeffs_fp16)),
        }
    np.savez_compressed(output_dir / "coeffs.npz", **flat_arrays)
    return metrics_all


def _make_coords_1d(shape: tuple[int, int], boundary: tuple[str, str], device) -> tuple[torch.Tensor, torch.Tensor]:
    axes = []
    for ax, mode in enumerate(boundary):
        a = 2.0 * torch.arange(shape[ax], device=device, dtype=torch.float32) / shape[ax] - 1.0
        if mode == "symmetry":
            a = (a + 1.0) / 2.0
        axes.append(a)
    return axes[0], axes[1]


def _pixel_size(shape: tuple[int, int], boundary: tuple[str, str], device) -> torch.Tensor:
    steps = [(1.0 if m == "symmetry" else 2.0) / shape[ax]
             for ax, m in enumerate(boundary)]
    return torch.tensor(steps, device=device, dtype=torch.float32)


def main(input_dir: str, ratio: float, output: str | None, device: str):
    input_dir = pathlib.Path(input_dir)
    if output is None:
        output_dir = input_dir / f"wavelet_ratio{ratio:g}"
    else:
        output_dir = pathlib.Path(output)
    os.makedirs(output_dir, exist_ok=True)

    print(f"Loading gaussian params from {input_dir / 'gaussians.npz'}")
    params_npz = np.load(input_dir / "gaussians.npz")
    params = {k: params_npz[k] for k in params_npz.files}

    config_files_path = pathlib.Path(__file__).parent / "config_files.yml"
    config_dir = pathlib.Path(__file__).parent / "configs"
    config = yaml.safe_load(open(config_dir / "gaussian_2d.yml"))
    file_paths = yaml.safe_load(open(config_files_path))
    data_dir = pathlib.Path(file_paths["5d_phi_dir"])

    wavelet_metrics = _wavelet_compress_params(params, ratio, output_dir)
    json.dump(wavelet_metrics, open(output_dir / "wavelet_metrics.json", "w"), indent=4)

    print("\nLoading 5D phi tensor...")
    X_5d = np.load(data_dir / f"dist_5d_phi{PHI}.npy")
    X_5d = torch.from_numpy(X_5d).to(torch.float32)

    y_indices = list(range(X_5d.shape[3] // 2 if Y_IDX is None else Y_IDX + N_Y_SLICES))
    x_indices = list(range(N_X_SLICES))

    spatial_shape = (X_5d.shape[0], X_5d.shape[1])
    H, W = spatial_shape
    boundary = tuple(config.get("boundary") or ["none", "none"])
    pixel_integral = bool(config.get("pixel_integral", False))
    device_t = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")

    coords_y, coords_x = _make_coords_1d(spatial_shape, boundary, device_t)
    pixel_size = _pixel_size(spatial_shape, boundary, device_t) if pixel_integral else None

    K = params["mu"].shape[2]
    B = N_X_SLICES
    model = GaussianSplats2D(
        n_gaussians=K,
        coords=torch.zeros(H * W, 2, device=device_t),
        values=torch.ones(B, H * W, device=device_t),
        init_scale=float(config.get("init_scale", 0.2)),
        boundary=boundary,
        pixel_size=pixel_size,
        shared_init=True,
    ).to(device_t)

    mu_full = torch.from_numpy(params["mu"]).to(torch.float32)        # (B, N_y, K, 2)
    scale_full = torch.from_numpy(params["scale"]).to(torch.float32)  # (B, N_y, K, 2)
    c_full = torch.from_numpy(params["c"]).to(torch.float32)          # (B, N_y, K)

    X_rec_full = torch.zeros(H, W, N_X_SLICES, len(y_indices))
    print(f"\nReconstructing {len(y_indices)} y-slices using wavelet-compressed params")
    for y_loop_idx, y_idx in enumerate(y_indices):
        X_batch = X_5d[:, :, :N_X_SLICES, y_idx].permute(2, 0, 1).contiguous()  # (B, H, W)
        X_flat = X_batch.reshape(B, -1).to(device_t)
        min_val = X_flat.min(dim=-1).values
        X_shift = X_flat - min_val[:, None]
        norm_scale = X_shift.abs().max(dim=-1).values.clamp(min=1e-12)

        with torch.no_grad():
            model.mu.copy_(mu_full[:, y_loop_idx].to(device_t))
            model.scale.copy_(scale_full[:, y_loop_idx].to(device_t))
            model.c.copy_(c_full[:, y_loop_idx].to(device_t))
            X_hat_norm = model(coords_y, coords_x)  # (B, H, W)
        X_hat = X_hat_norm * norm_scale[:, None, None] + min_val[:, None, None]
        X_rec_full[:, :, :, y_loop_idx] = X_hat.permute(1, 2, 0).cpu()

    X_orig = X_5d[:, :, x_indices][:, :, :, y_indices]
    global_mse = torch.mean((X_orig - X_rec_full) ** 2).item()
    peak = X_orig.abs().max().item()
    global_psnr = 10.0 * np.log10(peak ** 2 / global_mse) if global_mse > 0 else float("inf")

    moment_metrics = eval_moments(X_orig, X_rec_full, output_dir)

    global_metrics = {
        "mse": global_mse,
        "psnr": global_psnr,
        "wavelet_compression_ratio": ratio,
        **moment_metrics,
    }
    print("\nGlobal metrics (wavelet-compressed):")
    for k, v in global_metrics.items():
        print(f"  {k}: {v:.6g}" if isinstance(v, float) else f"  {k}: {v}")
    json.dump(global_metrics, open(output_dir / "global_metrics.json", "w"), indent=4)
    print(f"\nResults written to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Wavelet-compress saved gaussian parameter arrays and re-evaluate error/moments."
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Gaussian compression output dir (contains gaussians.npz).")
    parser.add_argument("--ratio", type=float, required=True,
                        help="Desired wavelet compression ratio (e.g. 10 → keep top 1/10 of coefficients).")
    parser.add_argument("--output", type=str, default=None,
                        help="Output dir for the wavelet results. Defaults to <input>/wavelet_ratio<R>/.")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    main(args.input, args.ratio, args.output, args.device)
