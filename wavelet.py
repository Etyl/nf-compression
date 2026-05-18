import os
import pathlib
import time

import numpy as np
import ptwt
import torch
import yaml


class WaveletCompressor:
    def __init__(self, config: dict):
        self.config: dict = config

    def _decompose(self, X: torch.Tensor):
        wavelet = self.config["wavelet"]
        level = self.config.get("level", None)
        mode = self.config["mode"]
        ndim = X.dim()
        if ndim == 1:
            return ptwt.wavedec(X, wavelet, level=level, mode=mode)
        if ndim == 2:
            return ptwt.wavedec2(X, wavelet, level=level, mode=mode)
        if ndim == 3:
            return ptwt.wavedec3(X, wavelet, level=level, mode=mode)
        return _separable_wavedec(X, wavelet, level, mode)

    def _reconstruct(self, coeffs, ndim: int) -> torch.Tensor:
        wavelet = self.config["wavelet"]
        if ndim == 1:
            return ptwt.waverec(coeffs, wavelet)
        if ndim == 2:
            return ptwt.waverec2(coeffs, wavelet)
        if ndim == 3:
            return ptwt.waverec3(coeffs, wavelet)
        return _separable_waverec(coeffs, wavelet, ndim)

    def _threshold_coeffs(self, coeffs):
        keep_fraction = float(np.clip(1.0 / self.config["compression_ratio"], 0.0, 1.0))
        if keep_fraction <= 0.0:
            return _map_tensors(coeffs, torch.zeros_like)
        if keep_fraction >= 1.0:
            return coeffs

        total = sum(t.numel() for t in _iter_tensors(coeffs))
        keep_count = max(1, int(np.ceil(keep_fraction * total)))

        # Pass 1: global max to set histogram range (O(1) memory per tensor)
        global_max = max(t.abs().max().item() for t in _iter_tensors(coeffs))
        if global_max == 0.0:
            return _map_tensors(coeffs, torch.zeros_like)

        # Pass 2: build histogram of abs values one tensor at a time
        n_bins = 65536
        hist = np.zeros(n_bins, dtype=np.int64)
        scale = (n_bins - 1) / global_max
        for t in _iter_tensors(coeffs):
            idx = (t.abs().cpu().float().numpy().ravel() * scale).astype(np.int32).clip(0, n_bins - 1)
            hist += np.bincount(idx, minlength=n_bins)

        # Find threshold: smallest value such that keep_count elements are >= it
        cumsum_from_top = np.cumsum(hist[::-1])
        i = int(np.searchsorted(cumsum_from_top, keep_count, side="left"))
        threshold = global_max * max(0, n_bins - 1 - i) / (n_bins - 1)

        return _map_tensors(
            coeffs,
            lambda t: torch.where(t.abs() >= threshold, t, torch.zeros_like(t)),
        )

    def compress(self, X_tensor: torch.Tensor, output_dir: pathlib.Path) -> tuple[dict, dict]:
        X = X_tensor.detach().to(torch.float32)
        ndim = X.dim()
        t0 = time.perf_counter()

        print("Computing wavelet coefficients...")
        coeffs = self._decompose(X)

        print("Selecting coefficients...")
        t_select = time.perf_counter()
        coeffs_thresh = self._threshold_coeffs(coeffs)
        del coeffs
        coeffs_thresh = _map_tensors(coeffs_thresh, lambda t: t.to(torch.float16))
        t_select = time.perf_counter() - t_select
        print(f"Coefficient selection took {t_select:.2f} seconds")

        t_compress = time.perf_counter() - t0
        print(f"Compression took {t_compress:.2f} seconds")

        os.makedirs(output_dir, exist_ok=True)
        flat_arrays = [t.cpu().numpy() for t in _iter_tensors(coeffs_thresh)]
        np.savez_compressed(output_dir / "coeffs.npz", *flat_arrays)

        coeffs_recon = _map_tensors(coeffs_thresh, lambda t: t.to(torch.float32))
        del coeffs_thresh
        self.X_hat = self._reconstruct(coeffs_recon, ndim).detach()
        del coeffs_recon
        yaml.dump(self.config, open(output_dir / "config.yaml", "w"))

        mse = ((X - self.X_hat) ** 2).mean().item()
        max_val = X.abs().max().item()
        psnr = 10 * np.log10(max_val ** 2 / mse) if mse > 0 else float("inf")
        metrics = {"mse": float(mse), "psnr": float(psnr), "time": t_compress, "selection_time": t_select}
        return {}, metrics

    def reconstruct(self, shape: tuple[int, ...]) -> torch.Tensor:
        if not hasattr(self, "X_hat"):
            raise ValueError("No compressed data found. Please run compress() first.")
        return self.X_hat.to(torch.float32).cpu()


def _iter_tensors(node):
    if isinstance(node, torch.Tensor):
        yield node
    elif isinstance(node, dict):
        for v in node.values():
            yield from _iter_tensors(v)
    elif isinstance(node, (list, tuple)):
        for v in node:
            yield from _iter_tensors(v)
    else:
        raise TypeError(f"Unexpected coefficient node type: {type(node)}")


def _map_tensors(node, fn):
    if isinstance(node, torch.Tensor):
        return fn(node)
    if isinstance(node, dict):
        return {k: _map_tensors(v, fn) for k, v in node.items()}
    if isinstance(node, tuple):
        mapped = tuple(_map_tensors(v, fn) for v in node)
        cls = type(node)
        if cls is tuple:
            return mapped
        try:
            return cls(*mapped)
        except TypeError:
            return mapped
    if isinstance(node, list):
        return [_map_tensors(v, fn) for v in node]
    raise TypeError(f"Unexpected coefficient node type: {type(node)}")


def _apply_at_depth(node, depth, fn):
    if depth == 0:
        return fn(node)
    return [_apply_at_depth(child, depth - 1, fn) for child in node]


def _separable_wavedec(X: torch.Tensor, wavelet: str, level, mode: str):
    """Fully separable N-D DWT via 1D wavedec applied along each axis."""
    coeffs = X
    for axis in range(X.dim()):
        coeffs = _apply_at_depth(
            coeffs,
            axis,
            lambda t, ax=axis: ptwt.wavedec(t, wavelet, level=level, mode=mode, axis=ax),
        )
    return coeffs


def _separable_waverec(coeffs, wavelet: str, ndim: int) -> torch.Tensor:
    """Inverse of :func:`_separable_wavedec`."""
    result = coeffs
    for axis in reversed(range(ndim)):
        result = _apply_at_depth(
            result,
            axis,
            lambda lst, ax=axis: ptwt.waverec(lst, wavelet, axis=ax),
        )
    return result
