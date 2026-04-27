import os
import pathlib
import time

import torch
import pywt
import numpy as np
import yaml


class WaveletCompressor:
    def __init__(self, config: dict):
        self.config: dict = config

    def _threshold_coeffs(self, coeffs: list) -> list:
        coeff_array, coeff_slices, coeff_shapes = pywt.ravel_coeffs(coeffs)
        del coeffs

        keep_fraction = float(np.clip(1.0 / self.config["compression_ratio"], 0.0, 1.0))
        if keep_fraction <= 0.0:
            coeff_array.fill(0)
        elif keep_fraction < 1.0:
            abs_coeff_array = np.abs(coeff_array)
            keep_count = max(1, int(np.ceil(keep_fraction * coeff_array.size)))
            kth = coeff_array.size - keep_count
            threshold = np.partition(abs_coeff_array.copy(), kth)[kth]
            coeff_array[abs_coeff_array <= threshold] = 0

        coeff_array = coeff_array.astype(np.float16, copy=False)
        return pywt.unravel_coeffs(
            coeff_array,
            coeff_slices,
            coeff_shapes,
            output_format="wavedecn",
        )

    def compress(self, X_tensor: torch.Tensor, output_dir: pathlib.Path) -> tuple[dict, dict]:
        # Move to CPU + numpy
        X = X_tensor.detach().cpu().numpy()
        t0 = time.perf_counter()

        # Wavelet decomposition (nD)
        wavelet = self.config["wavelet"]
        level = self.config.get("level", None)
        mode = self.config["mode"]
        print("Computing wavelet coefficients...")
        coeffs = pywt.wavedecn(X, wavelet=wavelet, level=level, mode=mode)

        print("Selecting coefficients...")
        t_select = time.perf_counter()
        coeffs_thresh = self._threshold_coeffs(coeffs)
        t_select = time.perf_counter() - t_select
        print(f"Coefficient selection took {t_select:.2f} seconds")

        t_compress = time.perf_counter() - t0
        print(f"Compression took {t_compress:.2f} seconds")

        self.X_hat = pywt.waverecn(coeffs_thresh, wavelet=wavelet, mode=mode)

        # Save compressed coefficients
        os.makedirs(output_dir, exist_ok=True)
        np.savez_compressed(output_dir / "coeffs.npz", *coeffs_thresh)
        yaml.dump(self.config, open(output_dir / "config.yaml", "w"))

        # Metrics
        mse = np.mean((X - self.X_hat) ** 2)
        max_val = np.max(np.abs(X))
        psnr = 10 * np.log10(max_val**2 / mse) if mse > 0 else float("inf")
        metrics = {"mse": float(mse), "psnr": float(psnr), "time": t_compress, "selection_time": t_select}

        return {}, metrics

    def reconstruct(self, shape: tuple[int, ...]) -> torch.Tensor:
        if not hasattr(self, "X_hat"):
            raise ValueError("No compressed data found. Please run compress() first.")

        X_rec = self.X_hat.astype(np.float32)
        return torch.from_numpy(X_rec)