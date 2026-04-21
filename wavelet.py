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
        # Flatten all coefficients into a single array to compute a global threshold
        all_coeffs = []
        for c in coeffs:
            if isinstance(c, dict):
                for v in c.values():
                    all_coeffs.append(v.ravel())
            else:
                all_coeffs.append(c.ravel())
        all_coeffs_flat = np.concatenate(all_coeffs)

        # Determine threshold so that only (1 / compression_ratio) of coefficients survive
        keep_fraction = 1.0 / self.config["compression_ratio"]
        keep_fraction = np.clip(keep_fraction, 0.0, 1.0)

        # Use the (1 - keep_fraction) quantile as the threshold
        threshold = np.quantile(np.abs(all_coeffs_flat), 1.0 - keep_fraction)

        # Zero out all coefficients below the threshold
        def threshold_array(arr):
            arr = np.where(np.abs(arr) > threshold, arr, 0)
            arr = arr.astype(np.float16)
            return arr

        coeffs_thresh = []
        for c in coeffs:
            if isinstance(c, dict):
                coeffs_thresh.append({k: threshold_array(v) for k, v in c.items()})
            else:
                coeffs_thresh.append(threshold_array(c))

        t_compress = time.perf_counter() - t0
        print(f"Compression took {t_compress:.2f} seconds")

        X_hat = pywt.waverecn(coeffs_thresh, wavelet=wavelet, mode=mode)


        # Save compressed coefficients
        os.makedirs(output_dir, exist_ok=True)
        np.savez_compressed(output_dir / "coeffs.npz", *coeffs_thresh)
        yaml.dump(self.config, open(output_dir / "config.yaml", "w"))

        # Metrics
        mse = np.mean((X - X_hat) ** 2)
        max_val = np.max(np.abs(X))
        psnr = 10 * np.log10(max_val**2 / mse) if mse > 0 else float("inf")
        metrics = {"mse": float(mse), "psnr": float(psnr), "time": t_compress}

        return {}, metrics
