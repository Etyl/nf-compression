import math
import os
import pathlib
import time

import imagecodecs
import numpy as np
import torch
import yaml


INT16_MAX = 32767


class Jpeg2kCompressor:
    def __init__(self, config: dict):
        self.config = config
        self.component_axis: int = int(config.get("component_axis", 0))
        self.mct: str = config.get("mct", "klt")
        if self.mct not in ("klt", "none"):
            raise ValueError(f"mct must be 'klt' or 'none', got {self.mct!r}")
        # NOTE: imagecodecs' `level` is a target quality in dB (higher = better
        # quality + more bytes), NOT a compression ratio.
        self.level: float = float(config.get("level", 50.0))
        self.reversible: bool = False

    def compress(self, X_tensor: torch.Tensor, output_dir: pathlib.Path) -> tuple[dict, dict]:
        X = X_tensor.detach().to(torch.float32).cpu().numpy()
        self._orig_shape = X.shape
        self._orig_dtype_size = 4  # float32

        t0 = time.perf_counter()

        # Map any-shape input to a (C, B, H, W) layout.
        X_cbhw, layout = _to_cbhw(X, self.component_axis)
        self._layout = layout
        C, B, H, W = X_cbhw.shape
        X_flat = X_cbhw.reshape(C, B * H * W)

        if self.mct == "klt" and C > 1:
            mean = X_flat.mean(axis=1, keepdims=True).astype(np.float32)
            Xc = X_flat - mean
            cov = (Xc @ Xc.T) / Xc.shape[1]
            eigvals, U = np.linalg.eigh(cov.astype(np.float64))
            U = U[:, ::-1].astype(np.float32)  # high-variance first
            Y_flat = U.T @ Xc
            self._mct_used = "klt"
        else:
            mean = np.zeros((C, 1), dtype=np.float32)
            U = np.eye(C, dtype=np.float32)
            Y_flat = X_flat
            self._mct_used = "none"

        Y = Y_flat.reshape(C, B, H, W)
        global_scale = float(np.abs(Y).max())
        if global_scale <= 0:
            global_scale = 1.0
        q = np.round(Y * (INT16_MAX / global_scale)).clip(-INT16_MAX, INT16_MAX).astype(np.int16)

        t_enc = time.perf_counter()
        bitstreams: list[bytes] = []
        q_hat = np.empty_like(q)  # what the decoder actually recovers (lossy)
        for c in range(C):
            for b in range(B):
                stream = imagecodecs.jpeg2k_encode(
                    np.ascontiguousarray(q[c, b]),
                    level=self.level,
                    reversible=self.reversible,
                )
                bitstreams.append(bytes(stream))
                # Decode back so metrics/reconstruction reflect the real lossy
                q_hat[c, b] = imagecodecs.jpeg2k_decode(stream).astype(np.int16)
        t_enc = time.perf_counter() - t_enc

        lengths = np.array([len(s) for s in bitstreams], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(lengths)])
        blob = np.frombuffer(b"".join(bitstreams), dtype=np.uint8)

        os.makedirs(output_dir, exist_ok=True)
        np.savez_compressed(
            output_dir / "coeffs.npz",
            U=U,
            mean=mean.astype(np.float32),
            global_scale=np.float32(global_scale),
            offsets=offsets,
            blob=blob,
            cbhw_shape=np.array([C, B, H, W], dtype=np.int64),
            orig_shape=np.array(X.shape, dtype=np.int64),
            layout_kind=np.array(layout["kind"], dtype="S8"),
            perm=np.array(layout.get("perm", ()), dtype=np.int64),
        )
        yaml.dump(self.config, open(output_dir / "config.yaml", "w"))

        t_compress = time.perf_counter() - t0

        # Reconstruct in-memory for metrics + later reconstruct() calls
        self.X_hat = self._reconstruct_arrays(U, mean, global_scale, q_hat)

        X_orig_t = X_tensor.detach().to(torch.float32).cpu()
        X_hat_t = torch.from_numpy(self.X_hat)
        mse = ((X_orig_t - X_hat_t) ** 2).mean().item()
        max_val = X_orig_t.abs().max().item()
        psnr = 10 * np.log10(max_val ** 2 / mse) if mse > 0 else float("inf")

        raw_bytes = int(np.prod(X.shape) * self._orig_dtype_size) if X.ndim > 0 else self._orig_dtype_size
        # Side-info: U + mean + scale (negligible compared to blob in real use)
        side_bytes = U.nbytes + mean.nbytes + 4 + offsets.nbytes
        compressed_bytes = int(blob.nbytes + side_bytes)
        ratio = raw_bytes / compressed_bytes

        metrics = {
            "mse": float(mse),
            "psnr": float(psnr),
            "time": t_compress,
            "encode_time": t_enc,
            "compressed_bytes": compressed_bytes,
            "compression_ratio": float(ratio),
        }
        return {}, metrics

    def reconstruct(self, shape: tuple[int, ...]) -> torch.Tensor:
        if not hasattr(self, "X_hat"):
            raise ValueError("No compressed data found. Please run compress() first.")
        return torch.from_numpy(self.X_hat).to(torch.float32)

    def _reconstruct_arrays(self, U, mean, global_scale, q) -> np.ndarray:
        C, B, H, W = q.shape
        Y = q.astype(np.float32) * (global_scale / INT16_MAX)
        Y_flat = Y.reshape(C, B * H * W)
        if self._mct_used == "klt":
            X_flat = U @ Y_flat + mean
        else:
            X_flat = Y_flat
        X_cbhw = X_flat.reshape(C, B, H, W)
        return _from_cbhw(X_cbhw, self._layout)


def _to_cbhw(X: np.ndarray, comp_axis: int) -> tuple[np.ndarray, dict]:
    """Reshape any-dim X into (C, B, H, W) for JPEG2000 + (optional) KLT.

    Strategy by ndim:
      - 0d  : (1, 1, 1, 1) — scalar.
      - 1d  : pad to next square and reshape to (1, 1, side, side).
      - 2d  : (1, 1, H, W) — one image, no components/batch.
      - >=3 : last two axes are the 2-D image; `comp_axis` (which must be
              among the first ndim-2 axes) becomes C; everything else is
              flattened into B.

    Returns (X_cbhw, layout) where `layout` carries the info needed by
    `_from_cbhw` to invert the reshape.
    """
    ndim = X.ndim

    if ndim == 0:
        return X.reshape(1, 1, 1, 1).astype(X.dtype), {"kind": "0d", "orig_shape": X.shape}

    if ndim == 1:
        N = int(X.shape[0])
        side = int(math.ceil(math.sqrt(max(N, 1))))
        pad = side * side - N
        if pad > 0:
            X_padded = np.concatenate([X, np.zeros(pad, dtype=X.dtype)])
        else:
            X_padded = X
        return (
            X_padded.reshape(1, 1, side, side),
            {"kind": "1d", "orig_shape": X.shape, "side": side, "pad": pad},
        )

    if ndim == 2:
        H, W = X.shape
        return X.reshape(1, 1, H, W), {"kind": "2d", "orig_shape": X.shape}

    # ndim >= 3
    if comp_axis < 0:
        comp_axis += ndim
    if comp_axis < 0 or comp_axis >= ndim - 2:
        raise ValueError(
            f"component_axis={comp_axis} invalid for ndim={ndim}; the last two axes are reserved for the 2-D image"
        )
    other = [i for i in range(ndim) if i != comp_axis and i < ndim - 2]
    perm = (comp_axis, *other, ndim - 2, ndim - 1)
    Xp = np.transpose(X, perm)
    C = Xp.shape[0]
    H, W = Xp.shape[-2], Xp.shape[-1]
    B = int(np.prod(Xp.shape[1:-2])) if Xp.ndim > 3 else 1
    return (
        Xp.reshape(C, B, H, W),
        {"kind": "nd", "orig_shape": X.shape, "perm": perm, "permuted_shape": Xp.shape},
    )


def _from_cbhw(X_cbhw: np.ndarray, layout: dict) -> np.ndarray:
    """Inverse of `_to_cbhw`."""
    kind = layout["kind"]

    if kind == "0d":
        return X_cbhw.reshape(layout["orig_shape"])

    if kind == "1d":
        N = int(layout["orig_shape"][0])
        return X_cbhw.reshape(-1)[:N].reshape(layout["orig_shape"])

    if kind == "2d":
        return X_cbhw.reshape(layout["orig_shape"])

    if kind == "nd":
        perm = layout["perm"]
        Xp = X_cbhw.reshape(layout["permuted_shape"])
        inv_perm = tuple(int(np.argsort(perm)[i]) for i in range(len(perm)))
        return np.transpose(Xp, inv_perm)

    raise ValueError(f"unknown layout kind {kind!r}")
