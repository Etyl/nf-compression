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
        self.threshold = config.get("threshold", 0.01)

    def compress(self, X_tensor: torch.Tensor, output_dir: pathlib.Path) -> tuple[dict, dict]:
        # Move to CPU + numpy
        X = X_tensor.detach().cpu().numpy()

        # Wavelet decomposition (nD)
        coeffs = pywt.wavedecn(X, wavelet=self.wavelet, level=self.level, mode="periodization")

        # Thresholding
        def threshold_array(arr):
            return np.where(np.abs(arr) > self.threshold, arr, 0)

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
