import os
import pathlib
import time
from math import log10

import numpy as np
import torch
from torch import Tensor
from torch import nn
from torch.profiler import profiler
import yaml
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from rich.progress import (
    BarColumn,
    Progress,
    ProgressColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.text import Text

from modules.utils import get_coords


SQRT2 = float(np.sqrt(2.0))
PI_HALF = float(np.pi / 2.0)
SQRT_PI_HALF = float(np.sqrt(np.pi / 2.0))
SCALE_EPS = 1e-6

_AMP_DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
    "float16": torch.float16,   "fp16": torch.float16,  "half": torch.float16,
    "float32": torch.float32,   "fp32": torch.float32,  "none": torch.float32,
}


def _safe_sigma(scale: Tensor) -> Tensor:
    return scale.abs() + SCALE_EPS


class RateColumn(ProgressColumn):
    def render(self, task) -> Text:
        speed = task.finished_speed or task.speed
        if speed is None:
            return Text("? it/s", style="progress.data.speed")
        return Text(f"{speed:.1f} it/s", style="progress.data.speed")


def make_progress() -> Progress:
    return Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        RateColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        refresh_per_second=4,
    )


def _image_axis(mu_ax: Tensor, mode: str) -> Tensor:
    if mode == "symmetry":
        # mirror at 0, wrap into [-0.5, 1.5]
        return ((-mu_ax + 0.5) % 2.0) - 0.5
    if mode == "periodicity":
        # nearest periodic image one period away on the opposite side of zero
        return torch.where(mu_ax < 0, mu_ax + 2.0, mu_ax - 2.0)
    raise ValueError(f"unknown boundary mode: {mode}")


def _replicate_axis(mu: Tensor, ax_idx: int, mode: str) -> Tensor:
    new_ax = _image_axis(mu[..., ax_idx], mode)
    other = mu[..., 1 - ax_idx]
    if ax_idx == 0:
        return torch.stack([new_ax, other], dim=-1)
    return torch.stack([other, new_ax], dim=-1)


def gaussian_image_positions(mu: Tensor, boundary: tuple) -> list:
    """For mu of shape [..., 2] (any leading dims, e.g. (K, 2) or (B, K, 2)),
    returns a list of mu tensors: the original plus one duplicate per non-"none"
    axis, forming the full cross product (1, 2, or 4 entries)."""
    images = [mu]
    for ax_idx, mode in enumerate(boundary):
        if mode == "none":
            continue
        images = images + [_replicate_axis(m, ax_idx, mode) for m in images]
    return images


def rasterize_gaussian(
    coords: Tensor, mu: Tensor, scale: Tensor, c: Tensor,
    boundary: tuple = ("none", "none"),
    pixel_size: Tensor | None = None,
) -> Tensor:
    """Per-gaussian rasterizer. mu (2,), scale (2,), c scalar; returns (N,).
    If `pixel_size` is given, evaluates the pixel-integrated Gaussian (erf);
    otherwise evaluates pointwise at pixel centers."""
    sigma = _safe_sigma(scale)
    total = torch.zeros(coords.shape[0], device=coords.device, dtype=coords.dtype)
    for mu_img in gaussian_image_positions(mu, boundary):
        if pixel_size is None:
            diff = (coords - mu_img[None, :]) / sigma[None, :]
            maha = (diff * diff).sum(-1)
            total = total + c * torch.exp(-0.5 * maha)
        else:
            sigma_sqrt2 = sigma * SQRT2
            lo = (coords - mu_img[None, :]) / sigma_sqrt2[None, :]
            hi = (coords + pixel_size[None, :] - mu_img[None, :]) / sigma_sqrt2[None, :]
            de = torch.erf(hi) - torch.erf(lo)
            coef = c * PI_HALF * sigma[0] * sigma[1] / (pixel_size[0] * pixel_size[1])
            total = total + coef * de[:, 0] * de[:, 1]
    return total


@torch.no_grad()
def compute_gaussian_weights(
    coords: Tensor, mu: Tensor, scale: Tensor, c: Tensor,
    boundary: tuple = ("none", "none"),
    pixel_size: Tensor | None = None,
) -> Tensor:
    """Vectorized over (B, K). weight[b, k] = ∑_pixels |g_{b,k}(pixel)|, where
    g_{b,k} folds in all boundary images of gaussian k of slice b. If
    `pixel_size` is given, uses the pixel-integrated Gaussian (erf).
    Accepts either:
      - mu (K, 2),    scale (K, 2),    c (K,)     → returns (K,)
      - mu (B, K, 2), scale (B, K, 2), c (B, K)   → returns (B, K)"""
    batched = mu.dim() == 3
    if not batched:
        mu, scale, c = mu[None], scale[None], c[None]
    B, K = c.shape
    sigma = _safe_sigma(scale)
    field = torch.zeros(B, coords.shape[0], K, device=coords.device, dtype=coords.dtype)
    for mu_img in gaussian_image_positions(mu, boundary):
        if pixel_size is None:
            diff = (coords[None, :, None, :] - mu_img[:, None, :, :]) / sigma[:, None, :, :]
            maha = (diff * diff).sum(-1)                                                   # (B, N, K)
            field = field + c[:, None, :] * torch.exp(-0.5 * maha)
        else:
            sigma_sqrt2 = sigma * SQRT2  # (B, K, 2)
            lo = (coords[None, :, None, :] - mu_img[:, None, :, :]) / sigma_sqrt2[:, None, :, :]
            hi = (coords[None, :, None, :] + pixel_size[None, None, None, :]
                  - mu_img[:, None, :, :]) / sigma_sqrt2[:, None, :, :]
            de = torch.erf(hi) - torch.erf(lo)                                             # (B, N, K, 2)
            coef = c * PI_HALF * sigma[..., 0] * sigma[..., 1] / (pixel_size[0] * pixel_size[1])
            field = field + coef[:, None, :] * de[..., 0] * de[..., 1]
    weights = field.abs().sum(dim=1)  # (B, K)
    return weights if batched else weights[0]


class GaussianSplats2D(nn.Module):
    """A bank of B independent gaussian splat fits over a shared (H, W) grid.
    All parameters carry a leading batch dim so the forward pass evaluates the
    B fits in one fused pass — `mu` (B, K, 2), `scale` (B, K, 2), `c` (B, K)."""

    def __init__(
        self,
        n_gaussians: int,
        coords: Tensor,
        values: Tensor,
        init_scale: float = 0.2,
        boundary: tuple = ("none", "none"),
        pixel_size: Tensor | None = None,
        shared_init: bool = True,
    ):
        super().__init__()
        device = values.device
        if values.dim() == 1:
            values = values[None]
        B = values.shape[0]
        K = n_gaussians

        if shared_init:
            # Single importance sample shared across the batch — aggregate |value|
            # across slices, then broadcast the same (mu, c) to every slice.
            probs = values.abs().clamp(min=1e-12).mean(dim=0)  # (N,)
            probs = probs / probs.sum()
            idx = torch.multinomial(probs, K, replacement=True)            # (K,)
            mu_init = coords[idx]                                          # (K, 2)
            c_init = values[:, idx].mean(dim=0)                            # (K,)
            self.mu = nn.Parameter(mu_init.unsqueeze(0).expand(B, -1, -1).clone())
            self.c = nn.Parameter(c_init.unsqueeze(0).expand(B, -1).clone())
        else:
            # Per-slice importance-sampled init by |value|.
            probs = values.abs().clamp(min=1e-12)
            probs = probs / probs.sum(dim=-1, keepdim=True)    # (B, N)
            idx = torch.multinomial(probs, K, replacement=True)            # (B, K)
            self.mu = nn.Parameter(coords[idx].clone())                                # (B, K, 2)
            self.c = nn.Parameter(torch.gather(values, 1, idx).clone())                # (B, K)
        self.scale = nn.Parameter(torch.full((B, K, 2), float(init_scale), device=device))
        self.boundary = tuple(boundary)
        self.pixel_integral = pixel_size is not None
        if self.pixel_integral:
            self.register_buffer("pixel_size", pixel_size.to(device))

    def forward(self, coords_y: Tensor, coords_x: Tensor) -> Tensor:
        """Factored eval on a regular grid (diagonal covariance).
        coords_y (H,), coords_x (W,) → (B, H, W) field. When `pixel_integral`
        is set, returns the per-pixel integral of the Gaussian (erf-based);
        otherwise the pointwise value at the pixel-corner coords. Both paths
        factor the (H, W) outer product as a batched matmul over K·M."""
        images = gaussian_image_positions(self.mu, self.boundary)   # list of (B, K, 2)
        M = len(images)
        if M == 1:
            mu_all, c_all, scale_all = self.mu, self.c, self.scale
        else:
            mu_all = torch.cat(images, dim=1)                       # (B, K*M, 2)
            c_all = self.c.repeat(1, M)                             # (B, K*M)
            scale_all = self.scale.repeat(1, M, 1)                  # (B, K*M, 2)
        sigma_all = _safe_sigma(scale_all)
        if self.pixel_integral:
            sigma_sqrt2 = sigma_all * SQRT2                                              # (B, K*M, 2)
            lo_y = (coords_y[None, :, None] - mu_all[:, None, :, 0]) / sigma_sqrt2[:, None, :, 0]
            hi_y = (coords_y[None, :, None] + self.pixel_size[0]
                    - mu_all[:, None, :, 0]) / sigma_sqrt2[:, None, :, 0]
            gy = torch.erf(hi_y) - torch.erf(lo_y)                                       # (B, H, K*M)
            lo_x = (coords_x[None, :, None] - mu_all[:, None, :, 1]) / sigma_sqrt2[:, None, :, 1]
            hi_x = (coords_x[None, :, None] + self.pixel_size[1]
                    - mu_all[:, None, :, 1]) / sigma_sqrt2[:, None, :, 1]
            gx = torch.erf(hi_x) - torch.erf(lo_x)                                       # (B, W, K*M)
            coef = c_all * PI_HALF * sigma_all[..., 0] * sigma_all[..., 1] / (
                self.pixel_size[0] * self.pixel_size[1]
            )                                                                            # (B, K*M)
            return torch.einsum("bhk,bwk->bhw", gy, gx * coef[:, None, :])
        dy = (coords_y[None, :, None] - mu_all[:, None, :, 0]) / sigma_all[:, None, :, 0]
        gy = torch.exp(-0.5 * dy * dy)                              # (B, H, K*M)
        dx = (coords_x[None, :, None] - mu_all[:, None, :, 1]) / sigma_all[:, None, :, 1]
        gx = torch.exp(-0.5 * dx * dx)                              # (B, W, K*M)
        return torch.einsum("bhk,bwk->bhw", gy, gx * c_all[:, None, :])


class GaussianSplattingCompressor:
    def __init__(self, config: dict, input_shape: tuple[int, ...]):
        # input_shape is the per-slice spatial shape (H, W).
        self.config = config.copy()
        self.input_shape = tuple(input_shape)
        self.device = torch.device(
            config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        raw_boundary = self.config.get("boundary") or ["none", "none"]
        if len(raw_boundary) != 2:
            raise ValueError(f"boundary must have 2 entries, got {raw_boundary}")
        allowed = {"none", "symmetry", "periodicity"}
        self.boundary = tuple((b if b is not None else "none").lower() for b in raw_boundary)
        for b in self.boundary:
            if b not in allowed:
                raise ValueError(f"boundary entry {b!r} not in {allowed}")
        self.config["boundary"] = list(self.boundary)
        self.coords = self._make_coords(self.input_shape)
        self.coords_y, self.coords_x = self._make_coords_1d(self.input_shape)
        self._model: GaussianSplats2D = None
        # Per-slice normalization parameters cached after compress().
        self._scale: Tensor | None = None    # (B,)
        self._min_val: Tensor | None = None  # (B,)
        # Optimizer persisted across compress() calls so Adam's momentum/variance
        # warm-starts the next batch (consistent with warm-started model params).
        self._optimizer: torch.optim.Adam | None = None
        self._opt_lr: float | None = None
        # Config-derived constants that don't change between calls.
        amp_key = str(self.config.get("amp_dtype", "none")).lower()
        self._amp_dtype: torch.dtype = _AMP_DTYPE_MAP[amp_key]
        self._use_amp: bool = self.device.type == "cuda" and self._amp_dtype != torch.float32
        self._log_metrics: bool = bool(self.config.get("logging", False))
        self._adj_reg: float = float(self.config.get("adjacency_reg", 0.0))
        # Persistent batch progress bar (reused across compress() calls to
        # avoid the main bar jittering when the batch row appears/disappears).
        self._batch_progress: Progress | None = None
        self._batch_task = None

    def _make_coords(self, shape: tuple[int, ...]) -> Tensor:
        # get_coords returns each axis in [-1, 1); remap symmetry axes to [0, 1).
        coords = get_coords(shape).to(self.device)
        for ax, mode in enumerate(self.boundary):
            if mode == "symmetry":
                coords[:, ax] = (coords[:, ax] + 1.0) / 2.0
        return coords

    def _make_coords_1d(self, shape: tuple[int, ...]) -> tuple[Tensor, Tensor]:
        """Per-axis 1D coords (y_axis (H,), x_axis (W,)) matching `_make_coords`."""
        axes = []
        for ax, mode in enumerate(self.boundary):
            a = 2.0 * torch.arange(shape[ax], device=self.device, dtype=torch.float32) / shape[ax] - 1.0
            if mode == "symmetry":
                a = (a + 1.0) / 2.0
            axes.append(a)
        return axes[0], axes[1]

    def _pixel_size(self, shape: tuple[int, ...]) -> Tensor:
        steps = [(1.0 if m == "symmetry" else 2.0) / shape[ax]
                 for ax, m in enumerate(self.boundary)]
        return torch.tensor(steps, device=self.device, dtype=torch.float32)

    def _build_model(self, coords: Tensor, values: Tensor) -> None:
        if self._model is not None:
            return
        pixel_size = self._pixel_size(self.input_shape) if self.config.get("pixel_integral", False) else None
        model = GaussianSplats2D(
            n_gaussians=int(self.config["n_gaussians"]),
            coords=coords,
            values=values,
            init_scale=float(self.config.get("init_scale", 0.2)),
            boundary=self.boundary,
            pixel_size=pixel_size,
            shared_init=bool(self.config.get("shared_init", True)),
        ).to(self.device)
        if self.config.get("compile", True):
            model = torch.compile(model, mode="reduce-overhead")
        self._model = model

    @property
    def model(self) -> GaussianSplats2D:
        if self._model is None:
            raise RuntimeError("model() called before compress(); no fitted model in memory.")
        return self._model

    def compress(
        self,
        X: Tensor,
        output_dirs: pathlib.Path | str | list,
        progress: Progress | None = None,
    ) -> tuple[list[dict] | dict, list[dict] | dict]:
        """Fit B slices in parallel on a single fused forward/backward.
        - X: (B, H, W) or (H, W). Each slice is normalized independently.
        - output_dirs: a list of B paths (one per slice), or a single parent path
          (in which case slice_<b>/ subdirs are created)."""
        squeeze_out = False
        if X.dim() == 2:
            X = X[None]
            squeeze_out = True
        B = X.shape[0]

        if isinstance(output_dirs, (str, pathlib.Path)):
            base = pathlib.Path(output_dirs)
            output_dirs = [base / f"slice_{b:03d}" for b in range(B)]
        else:
            output_dirs = [pathlib.Path(d) for d in output_dirs]
        if len(output_dirs) != B:
            raise ValueError(f"got {len(output_dirs)} output_dirs for B={B} slices")

        # Per-slice normalization to [0, 1] on a positive-shifted copy.
        X_flat = X.reshape(B, -1).to(self.device)
        min_val = X_flat.min(dim=-1).values                                  # (B,)
        X_shift = X_flat - min_val[:, None]
        scale = X_shift.abs().max(dim=-1).values.clamp(min=1e-12)            # (B,)
        values = X_shift / scale[:, None]                                    # (B, N)
        self._min_val = min_val
        self._scale = scale
        self.config["scale"] = scale.detach().cpu().tolist()
        self.config["min_val"] = min_val.detach().cpu().tolist()

        self._build_model(self.coords, values)

        n_iters = int(self.config.get("n_iters", 2000))
        lr = float(self.config.get("lr", 1e-2))
        log_every = max(1, n_iters // 100)
        if self._optimizer is None or self._opt_lr != lr:
            self._optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
            self._opt_lr = lr
        optim = self._optimizer

        profile = self.config.get("profile", False)
        if profile:
            prof = profiler.profile(
                activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA],
                schedule=profiler.schedule(wait=1, warmup=1, active=1),
                on_trace_ready=profiler.tensorboard_trace_handler("./log"),
                record_shapes=False,
                with_stack=True,
            )
            prof.__enter__()

        log_metrics = self._log_metrics
        peak = X_flat.abs().max(dim=-1).values                               # (B,)
        peak2 = (peak ** 2).detach().cpu().numpy()
        scale_sq = (scale ** 2).detach()

        adj_reg = self._adj_reg
        use_adj_reg = B > 1 and adj_reg > 0

        metrics_iters: list[int] = []
        per_iter_mse: list[list[float]] = [[] for _ in range(B)]
        per_iter_psnr: list[list[float]] = [[] for _ in range(B)]

        if log_metrics:
            with torch.no_grad():
                init_pred = self.model(self.coords_y, self.coords_x)         # (B, H, W)
            init_pred_imgs = (
                init_pred * scale[:, None, None] + min_val[:, None, None]
            ).cpu().numpy()
            X_imgs = X.cpu().numpy().reshape(B, *self.input_shape)
            for b in range(B):
                os.makedirs(output_dirs[b], exist_ok=True)
                fig, axes = plt.subplots(1, 2, figsize=(8, 4))
                vmin, vmax = float(X_imgs[b].min()), float(X_imgs[b].max())
                axes[0].imshow(X_imgs[b], cmap="gray", vmin=vmin, vmax=vmax)
                axes[0].set_title("Original")
                axes[0].axis("off")
                axes[1].imshow(init_pred_imgs[b], cmap="gray", vmin=vmin, vmax=vmax)
                axes[1].set_title("Initial approximation")
                axes[1].axis("off")
                fig.tight_layout()
                plt.savefig(output_dirs[b] / "initial_approximation.svg")
                plt.close()

        own_progress = progress is None
        if own_progress:
            progress = make_progress()
            progress.start()
        description = f"Batch fit (B={B})"
        if self._batch_progress is progress and self._batch_task is not None:
            batch_task = self._batch_task
            progress.reset(batch_task, total=n_iters, description=description)
        else:
            batch_task = progress.add_task(description, total=n_iters)
            self._batch_progress = progress
            self._batch_task = batch_task
        t0 = time.perf_counter()
        for it in range(n_iters):
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, dtype=self._amp_dtype, enabled=self._use_amp):
                pred = self.model(self.coords_y, self.coords_x).flatten(1)     # (B, N)
                mse_per_slice = ((pred - values) ** 2).mean(dim=-1)            # (B,)
                # Sum across slices — params are independent per slice, so each
                # slice's gradient comes from its own term.
                loss = mse_per_slice.sum() + 0.001 * self.model.c.abs().mean()
                if use_adj_reg:
                    adj_loss = (
                        ((self.model.mu[1:]    - self.model.mu[:-1])    ** 2).mean()
                        + ((self.model.scale[1:] - self.model.scale[:-1]) ** 2).mean()
                        + ((self.model.c[1:]     - self.model.c[:-1])     ** 2).mean()
                    )
                    loss = loss + adj_reg * adj_loss
            loss.backward()
            optim.step()
            if profile:
                prof.step()
            if log_metrics and (it + 1) % log_every == 0:
                with torch.no_grad():
                    mse_real = (mse_per_slice.detach() * scale_sq).cpu().tolist()
                metrics_iters.append(it + 1)
                for b, mse_b in enumerate(mse_real):
                    per_iter_mse[b].append(mse_b)
                    psnr_b = (10 * log10(peak2[b] / mse_b)) if mse_b > 0 else float("inf")
                    per_iter_psnr[b].append(psnr_b)
            progress.advance(batch_task)
        t_fit = time.perf_counter() - t0
        if profile:
            prof.__exit__(None, None, None)

        self._finetune_moments(values, progress=progress)

        if own_progress:
            progress.remove_task(batch_task)
            progress.stop()
            self._batch_progress = None
            self._batch_task = None

        # Per-slice final metrics on the original (unnormalized) scale.
        with torch.no_grad():
            X_hat_norm = self.model(self.coords_y, self.coords_x).flatten(1)  # (B, N)
        X_hat = X_hat_norm * scale[:, None] + min_val[:, None]                # (B, N)
        mse_final = ((X_hat - X_flat) ** 2).mean(dim=-1).detach().cpu().numpy()  # (B,)

        eval_metrics_list: list[dict] = []
        train_metrics_list: list[dict] = []
        moments = self.compute_moments(X)
        for b in range(B):
            mse_b = float(mse_final[b])
            psnr_b = (10 * log10(peak2[b] / mse_b)) if mse_b > 0 else float("inf")
            eval_metrics_list.append({
                "mse": mse_b,
                "psnr": psnr_b,
                "time": t_fit,
                "M0_base": moments["base"]["M0"][b],
                "M0_reconstructed": moments["reconstructed"]["M0"][b],
                "M0_gaussian": moments["gaussian"]["M0"][b],
                # TODO check if right axis for M1 error
                "M1_base": moments["base"]["M1_axis0"][b],
                "M1_reconstructed": moments["reconstructed"]["M1_axis0"][b],
                "M1_gaussian": moments["gaussian"]["M1_axis0"][b],
            })
            train_metrics_list.append({"loss": float(loss.item()), "time": t_fit})

        # Per-slice training-curve plots / npz dumps.
        if log_metrics and metrics_iters:
            for b in range(B):
                os.makedirs(output_dirs[b], exist_ok=True)
                fig, ax = plt.subplots()
                ax.set_xlabel("Iteration")
                ax.set_ylabel("PSNR (dB)", color="tab:red")
                ax.plot(metrics_iters, per_iter_psnr[b], color="tab:red", label="PSNR")
                ax.tick_params(axis="y", labelcolor="tab:red")
                plt.title("Training PSNR")
                fig.tight_layout()
                plt.savefig(output_dirs[b] / "training_metrics.svg")
                plt.close()
                np.savez(
                    output_dirs[b] / "training_metrics.npz",
                    iters=np.array(metrics_iters),
                    mse=np.array(per_iter_mse[b]),
                    psnr=np.array(per_iter_psnr[b]),
                )

        # Vectorized per-slice weights (B, K).
        weights_all = compute_gaussian_weights(
            self.coords, self.model.mu, self.model.scale, self.model.c,
            self.boundary,
            pixel_size=getattr(self.model, "pixel_size", None),
        ).detach().cpu().numpy()

        mu_np = self.model.mu.detach().cpu().numpy()         # (B, K, 2)
        scale_np = self.model.scale.detach().cpu().numpy()   # (B, K, 2)
        c_np = self.model.c.detach().cpu().numpy()           # (B, K)
        X_hat_full = X_hat.reshape(B, *self.input_shape).detach().cpu().numpy()

        if self.config.get("save_slice_info", False):
            for b in range(B):
                self._save_slice_analysis(
                    X_slice=X[b].detach().cpu().numpy(),
                    X_rec_init=X_hat_full[b].copy(),
                    output_dir=output_dirs[b],
                    weights=weights_all[b],
                    mu_np=mu_np[b], scale_np=scale_np[b], c_np=c_np[b],
                    scale_b=float(scale[b].item()),
                )
                slice_cfg = {**self.config,
                            "scale": float(scale[b].item()),
                            "min_val": float(min_val[b].item())}
                yaml.dump(slice_cfg, open(output_dirs[b] / "config.yaml", "w"))

        if squeeze_out:
            return train_metrics_list[0], eval_metrics_list[0]
        return train_metrics_list, eval_metrics_list

    @torch.no_grad()
    def _save_slice_analysis(
        self, X_slice, X_rec_init, output_dir, weights, mu_np, scale_np, c_np, scale_b,
    ):
        """Per-slice post-fit dumps: weight histogram, partial-reconstruction PSNR,
        per-gaussian ellipse overlays, gaussians.npz."""
        os.makedirs(output_dir, exist_ok=True)

        plt.figure()
        bins = np.logspace(np.log10(weights.min()), np.log10(weights.max()), 20)
        plt.hist(weights, bins=bins)
        plt.xscale("log")
        plt.xlabel("Gaussian weight sum")
        plt.ylabel("Count")
        plt.title("Distribution of Gaussian weights")
        plt.tight_layout()
        plt.savefig(output_dir / "gaussian_weights_histogram.svg")
        plt.close()

        idx_weights = np.argsort(weights)
        peak2 = float(np.abs(X_slice).max() ** 2)
        X_rec = X_rec_init  # already in original (unnormalized) units
        psnr_rec = [10 * log10(peak2 / np.mean((X_rec - X_slice) ** 2))]
        mu_t = torch.tensor(mu_np, device=self.device)
        scale_t = torch.tensor(scale_np, device=self.device)
        c_t = torch.tensor(c_np, device=self.device)
        for k in idx_weights:
            x_k = rasterize_gaussian(
                self.coords, mu_t[k], scale_t[k], c_t[k],
                self.boundary,
                pixel_size=getattr(self.model, "pixel_size", None),
            )
            X_rec = X_rec - x_k.cpu().numpy().reshape(self.input_shape) * scale_b
            mse_rec = float(np.mean((X_rec - X_slice) ** 2))
            psnr_rec.append(10 * log10(peak2 / mse_rec) if mse_rec > 0 else float("inf"))

        plt.figure()
        plt.plot(np.arange(len(psnr_rec) - 1, -1, -1), psnr_rec)
        plt.xlabel("Number of top-weighted gaussians included")
        plt.ylabel("PSNR of partial reconstruction (dB)")
        plt.title("PSNR of partial reconstructions vs number of gaussians")
        plt.grid()
        plt.tight_layout()
        plt.savefig(output_dir / "partial_reconstruction_psnr.svg")
        plt.close()

        gaussians_dir = output_dir / "gaussians_individual"
        os.makedirs(gaussians_dir, exist_ok=True)
        X_img = X_slice.reshape(self.input_shape)
        H, W = self.input_shape

        def coord_to_pixel(v, size, mode):
            return v * size if mode == "symmetry" else (v + 1.0) * size / 2.0

        def scale_to_pixel(v, size, mode):
            return v * size if mode == "symmetry" else v * size / 2.0

        if self.config.get("logging", False):
            for idx_weight in idx_weights:
                idx_weight = int(idx_weight)
                mu = mu_np[idx_weight]
                s = scale_np[idx_weight]
                cy = coord_to_pixel(mu[0], H, self.boundary[0])
                cx = coord_to_pixel(mu[1], W, self.boundary[1])
                _, ax = plt.subplots()
                ax.imshow(X_img, cmap="gray")
                ax.add_patch(
                    Ellipse(
                        (cx, cy),
                        width=2 * scale_to_pixel(s[1], W, self.boundary[1]),
                        height=2 * scale_to_pixel(s[0], H, self.boundary[0]),
                        edgecolor="red", facecolor="none", linewidth=1.5,
                    )
                )
                ax.set_title(
                    f"weight idx={idx_weight}, scale=({s[0]:.4f}, {s[1]:.4f}) \n "
                    f"mu=({mu[0]:.4f}, {mu[1]:.4f}) c={c_np[idx_weight]:.4f}"
                )
                plt.tight_layout()
                plt.savefig(gaussians_dir / f"gaussian_{idx_weight:04d}.png")
                plt.close()

        np.savez_compressed(
            output_dir / "gaussians.npz",
            mu=mu_np, scale=scale_np, c=c_np,
        )

    def compute_moments(self, X: Tensor) -> dict:
        """Batched moments. X may be (B, H, W) or (H, W); each base/reconstructed/
        gaussian field is a list of length B."""
        if X.dim() == 2:
            X = X[None]
        B = X.shape[0]
        scale = self._scale if self._scale is not None else torch.tensor(
            [self.config["scale"]] * B if not isinstance(self.config["scale"], list) else self.config["scale"],
            device=self.device, dtype=torch.float32,
        )
        min_val = self._min_val if self._min_val is not None else torch.tensor(
            [self.config["min_val"]] * B if not isinstance(self.config["min_val"], list) else self.config["min_val"],
            device=self.device, dtype=torch.float32,
        )
        X_norm = (X.reshape(B, -1).to(self.device) - min_val[:, None]) / scale[:, None]   # (B, N)

        pixel_size = self._pixel_size(self.input_shape)
        pixel_area = (pixel_size[0] * pixel_size[1]).item()
        pixel_center = self.coords + 0.5 * pixel_size[None, :]                            # (N, 2)

        def discrete(values: Tensor) -> dict:
            m0 = (values.sum(dim=-1) * pixel_area).tolist()                                # length-B
            m1 = (pixel_center[None, :, :] * values[:, :, None]).sum(dim=1) * pixel_area   # (B, 2)
            return {"M0": m0, "M1_axis0": m1[:, 0].tolist(), "M1_axis1": m1[:, 1].tolist()}

        base = discrete(X_norm)
        with torch.no_grad():
            X_hat_norm = self.model(self.coords_y, self.coords_x).flatten(1)               # (B, N)
            reconstructed = discrete(X_hat_norm)
            M0, M1_0, M1_1 = self._gaussian_moments_analytic()
        gaussian = {
            "M0":       M0.tolist(),
            "M1_axis0": M1_0.tolist(),
            "M1_axis1": M1_1.tolist(),
        }
        return {"base": base, "reconstructed": reconstructed, "gaussian": gaussian}

    def _gaussian_moments_analytic(self) -> tuple[Tensor, Tensor, Tensor]:
        """Analytic (M0, M1_axis0, M1_axis1) of the fitted gaussian field over
        the canonical domain ([-1, 1] or [0, 1] for symmetry-mirrored axes).
        Each tensor is (B,) and retains grad through the model parameters —
        wrap in `torch.no_grad()` for eval-only callers."""
        a_y, b_y = (0.0, 1.0) if self.boundary[0] == "symmetry" else (-1.0, 1.0)
        a_x, b_x = (0.0, 1.0) if self.boundary[1] == "symmetry" else (-1.0, 1.0)

        images = gaussian_image_positions(self.model.mu, self.boundary)
        M = len(images)
        mu_all = torch.cat(images, dim=1)                                                  # (B, K*M, 2)
        c_all = self.model.c.repeat(1, M)                                                  # (B, K*M)
        scale_all = _safe_sigma(self.model.scale).repeat(1, M, 1)                          # (B, K*M, 2)

        def axis_int(mu: Tensor, sigma: Tensor, a: float, b: float) -> tuple[Tensor, Tensor]:
            za = (a - mu) / (sigma * SQRT2)
            zb = (b - mu) / (sigma * SQRT2)
            int_g = sigma * SQRT_PI_HALF * (torch.erf(zb) - torch.erf(za))
            exp_a = torch.exp(-0.5 * ((a - mu) / sigma) ** 2)
            exp_b = torch.exp(-0.5 * ((b - mu) / sigma) ** 2)
            int_yg = sigma * sigma * (exp_a - exp_b) + mu * int_g
            return int_g, int_yg

        Iy, IyY = axis_int(mu_all[..., 0], scale_all[..., 0], a_y, b_y)   # (B, K*M)
        Ix, IxX = axis_int(mu_all[..., 1], scale_all[..., 1], a_x, b_x)   # (B, K*M)
        return (
            (c_all * Iy  * Ix ).sum(dim=-1),
            (c_all * IyY * Ix ).sum(dim=-1),
            (c_all * Iy  * IxX).sum(dim=-1),
        )

    def _finetune_moments(self, values: Tensor, progress: Progress | None = None) -> None:
        """Post-training finetune that matches the gaussian model's M0/M1 to
        the base (normalised) data's moments while keeping the MSE small.
        No-op when `config["moment_finetune"]["n_iters"]` is 0.

        values: (B, N) per-slice normalised targets (the same tensor that the
        main fit loop optimises against)."""
        cfg = self.config.get("moment_finetune") or {}
        n_iters = int(cfg.get("n_iters", 0))
        if n_iters <= 0:
            return
        lr = float(cfg.get("lr", 1e-3))
        w_mse = float(cfg.get("weight_mse", 1.0))
        w_m0 = float(cfg.get("weight_m0", 1.0))
        w_m1 = float(cfg.get("weight_m1", 1.0))

        # Target moments from the base (normalised) data — discrete sum over
        # pixel centres, matching the convention used in compute_moments.
        pixel_size = self._pixel_size(self.input_shape)
        pixel_area = (pixel_size[0] * pixel_size[1]).item()
        pixel_center = self.coords + 0.5 * pixel_size[None, :]                              # (N, 2)
        with torch.no_grad():
            m0_target = values.sum(dim=-1) * pixel_area                                     # (B,)
            m1_target = (pixel_center[None, :, :] * values[:, :, None]).sum(dim=1) * pixel_area  # (B, 2)
            # Per-moment squared scale so weight_m0/weight_m1 are commensurate
            # regardless of the raw amplitudes of M0 and M1 across the batch.
            m0_scale_sq = m0_target.abs().max().clamp(min=1e-12) ** 2
            m1_scale_sq = m1_target.abs().amax(dim=0).clamp(min=1e-12) ** 2                # (2,)

        optim = torch.optim.Adam(self.model.parameters(), lr=lr)
        own_progress = progress is None
        if own_progress:
            progress = make_progress()
            progress.start()
        task = progress.add_task("Moment finetune", total=n_iters)
        try:
            for _ in range(n_iters):
                optim.zero_grad(set_to_none=True)
                with torch.autocast(device_type=self.device.type, dtype=self._amp_dtype, enabled=self._use_amp):
                    pred = self.model(self.coords_y, self.coords_x).flatten(1)              # (B, N)
                    mse = ((pred - values) ** 2).mean()
                    m0, m1_0, m1_1 = self._gaussian_moments_analytic()
                    loss_m0 = ((m0 - m0_target) ** 2).mean() / m0_scale_sq
                    loss_m1 = (
                        ((m1_0 - m1_target[:, 0]) ** 2).mean() / m1_scale_sq[0]
                        + ((m1_1 - m1_target[:, 1]) ** 2).mean() / m1_scale_sq[1]
                    )
                    loss = w_mse * mse + w_m0 * loss_m0 + w_m1 * loss_m1
                loss.backward()
                optim.step()
                progress.advance(task)
        finally:
            progress.remove_task(task)
            if own_progress:
                progress.stop()

    def reconstruct(self, shape: tuple[int, ...]) -> Tensor:
        """Returns (B, H, W) where B is the batch the model was fit on."""
        if self._model is None:
            raise RuntimeError("reconstruct() called before compress(); no fitted model in memory.")
        spatial = tuple(shape) if len(shape) == 2 else tuple(shape[1:])
        if spatial == self.input_shape:
            coords_y, coords_x = self.coords_y, self.coords_x
        else:
            coords_y, coords_x = self._make_coords_1d(spatial)
        with torch.no_grad():
            X_hat = self._model(coords_y, coords_x)                                        # (B, H, W)
        scale = self._scale.to(X_hat)
        min_val = self._min_val.to(X_hat)
        X_hat = X_hat * scale[:, None, None] + min_val[:, None, None]
        return X_hat.cpu()
