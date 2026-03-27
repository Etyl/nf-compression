import os
import pathlib

import torch
import pywt
import numpy as np
import yaml


class WaveletCompressor:
    def __init__(self, config: dict):
        self.config: dict = config
        self.wavelet = config.get("wavelet", "db1")
        self.level = config.get("level", None)

    def compress(self, X_tensor: torch.Tensor, output_dir: pathlib.Path) -> tuple[dict, dict]:
        # Move to CPU + numpy
        X = X_tensor.detach().cpu().numpy()

        # Wavelet decomposition (nD)
        coeffs = pywt.wavedecn(X, wavelet=self.wavelet, level=self.level, mode="periodization")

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
            return np.where(np.abs(arr) > threshold, arr, 0)

        coeffs_thresh = []
        for c in coeffs:
            if isinstance(c, dict):
                coeffs_thresh.append({k: threshold_array(v) for k, v in c.items()})
            else:
                coeffs_thresh.append(threshold_array(c))

        X_hat = pywt.waverecn(coeffs_thresh, wavelet=self.wavelet, mode="periodization")


        # Save compressed coefficients
        os.makedirs(output_dir, exist_ok=True)
        np.savez_compressed(output_dir / "coeffs.npz", *coeffs_thresh)
        yaml.dump(self.config, open(output_dir / "config.yaml", "w"))

        # Metrics
        mse = np.mean((X - X_hat) ** 2)
        max_val = np.max(np.abs(X))
        psnr = 10 * np.log10(max_val**2 / mse) if mse > 0 else float("inf")
        metrics = {"mse": float(mse), "psnr": float(psnr)}

        return {}, metrics
