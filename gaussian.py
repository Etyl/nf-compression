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
from tqdm import tqdm

from modules.utils import get_coords


SQRT2 = float(np.sqrt(2.0))
PI_HALF = float(np.pi / 2.0)
SQRT_PI_HALF = float(np.sqrt(np.pi / 2.0))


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
    """For mu of shape [..., 2] and a per-axis boundary tuple, returns
    a list of mu tensors: the original plus one duplicate per non-"none" axis,
    forming the full cross product (1, 2, or 4 entries)."""
    images = [mu]
    for ax_idx, mode in enumerate(boundary):
        if mode == "none":
            continue
        images = images + [_replicate_axis(m, ax_idx, mode) for m in images]
    return images


@torch.no_grad()
def compute_gaussian_weights(
    coords: Tensor, mu: Tensor, scale: Tensor, c: Tensor,
    boundary: tuple = ("none", "none"),
    pixel_size: Tensor | None = None,
) -> Tensor:
    weights = torch.zeros(mu.shape[0], device=coords.device)  # [K]
    for k in range(mu.shape[0]):
        weights[k] = rasterize_gaussian(
            coords, mu[k], scale[k], c[k], boundary, pixel_size
        ).abs().sum()
    return weights


def rasterize_gaussian(
    coords: Tensor, mu: Tensor, scale: Tensor, c: Tensor,
    boundary: tuple = ("none", "none"),
    pixel_size: Tensor | None = None,
) -> Tensor:
    """If pixel_size is given, returns the gaussian's average over each
    pixel [coord, coord + pixel_size] via the closed-form erf integral;
    otherwise point-samples at coord."""
    total = torch.zeros(coords.shape[0], device=coords.device, dtype=coords.dtype)
    for mu_img in gaussian_image_positions(mu, boundary):
        if pixel_size is None:
            diff = (coords - mu_img[None, :]) / scale[None, :]
            maha = (diff * diff).sum(-1)
            total = total + c * torch.exp(-0.5 * maha)
        else:
            sigma_sqrt2 = scale * SQRT2  # [2]
            lo = (coords - mu_img[None, :]) / sigma_sqrt2[None, :]
            hi = (coords + pixel_size[None, :] - mu_img[None, :]) / sigma_sqrt2[None, :]
            de = torch.erf(hi) - torch.erf(lo)  # [N, 2]
            coef = c * PI_HALF * scale[0] * scale[1] / (pixel_size[0] * pixel_size[1])
            total = total + coef * de[:, 0] * de[:, 1]
    return total


class GaussianSplats2D(nn.Module):
    def __init__(
        self,
        n_gaussians: int,
        coords: Tensor,
        values: Tensor,
        pixel_size: Tensor,
        init_scale: float = 0.2,
        boundary: tuple = ("none", "none"),
    ):
        super().__init__()
        device = values.device
        K = n_gaussians

        # Importance-sample init positions by |value| so splats start where signal is.
        probs = values.abs().flatten().clamp(min=1e-12)
        probs = probs / probs.sum()
        idx = torch.multinomial(probs, K, replacement=True)

        self.mu = nn.Parameter(coords[idx].clone())
        self.scale = nn.Parameter(torch.full((K, 2), float(init_scale), device=device))
        self.c = nn.Parameter(values.flatten()[idx].clone())
        self.boundary = tuple(boundary)
        self.register_buffer("pixel_size", pixel_size.to(device))

    def forward(self, coords: Tensor) -> Tensor:
        # coords: [N, 2] -> [N]. Returns the gaussian field's pixel-average
        # over each pixel [coord, coord + pixel_size].
        images = gaussian_image_positions(self.mu, self.boundary)
        if len(images) == 1:
            mu_all = self.mu
            c_all = self.c
            scale_all = self.scale
        else:
            mu_all = torch.cat(images, dim=0)                       # [K*M, 2]
            c_all = self.c.repeat(len(images))                      # [K*M]
            scale_all = self.scale.repeat(len(images), 1)           # [K*M, 2]
        sigma_sqrt2 = scale_all * SQRT2                             # [K*M, 2]
        lo = (coords[:, None, :] - mu_all[None, :, :]) / sigma_sqrt2[None, :, :]
        hi = (coords[:, None, :] + self.pixel_size[None, None, :] - mu_all[None, :, :]) / sigma_sqrt2[None, :, :]
        de = torch.erf(hi) - torch.erf(lo)                          # [N, K*M, 2]
        coef = c_all * PI_HALF * scale_all[:, 0] * scale_all[:, 1] / (
            self.pixel_size[0] * self.pixel_size[1]
        )                                                            # [K*M]
        return (coef[None, :] * de[..., 0] * de[..., 1]).sum(dim=1)


class GaussianSplattingCompressor:
    def __init__(self, config: dict, input_shape: tuple[int, ...]):
        self.config = config.copy()
        self.input_shape = input_shape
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
        self.coords = self._make_coords(input_shape)
        self._model: GaussianSplats2D = None

    def _make_coords(self, shape: tuple[int, ...]) -> Tensor:
        # get_coords returns each axis in [-1, 1); remap symmetry axes to [0, 1).
        coords = get_coords(shape).to(self.device)
        for ax, mode in enumerate(self.boundary):
            if mode == "symmetry":
                coords[:, ax] = (coords[:, ax] + 1.0) / 2.0
        return coords

    def _pixel_size(self, shape: tuple[int, ...]) -> Tensor:
        # Per-axis pixel width: 1/N on symmetry axes, 2/N elsewhere.
        steps = [(1.0 if m == "symmetry" else 2.0) / shape[ax]
                 for ax, m in enumerate(self.boundary)]
        return torch.tensor(steps, device=self.device, dtype=torch.float32)

    def _build_model(self, coords: Tensor, values: Tensor) -> None:
        if self._model is not None:
            return

        model = GaussianSplats2D(
            n_gaussians=int(self.config["n_gaussians"]),
            coords=coords,
            values=values,
            pixel_size=self._pixel_size(self.input_shape),
            init_scale=float(self.config.get("init_scale", 0.2)),
            boundary=self.boundary,
        ).to(self.device)

        # Check if os is Linux
        if self.config.get("compile", True):
            model = torch.compile(model, mode="reduce-overhead")

        self._model = model

    @property
    def model(self) -> GaussianSplats2D:
        if self._model is None:
            raise RuntimeError("model() called before compress(); no fitted model in memory.")
        return self._model

    def compress(self, X: Tensor, output_dir: pathlib.Path) -> tuple[dict, dict]:
        min_val = X.min().item()
        X_norm = (X - min_val).float()
        scale = X_norm.abs().max().item()
        X_norm = X_norm / scale
        self.config["scale"] = scale
        self.config["min_val"] = min_val

        values = X_norm.reshape(-1).to(self.device)
        self._build_model(self.coords, values)

        n_iters = int(self.config.get("n_iters", 2000))
        lr = float(self.config.get("lr", 1e-2))
        log_every = max(1, n_iters // 100)
        optim = torch.optim.Adam(self.model.parameters(), lr=lr)

        amp_dtype_map = {
            "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
            "float16": torch.float16, "fp16": torch.float16, "half": torch.float16,
            "float32": torch.float32, "fp32": torch.float32, "none": torch.float32,
        }
        amp_dtype = amp_dtype_map[str(self.config.get("amp_dtype", "none")).lower()]
        use_amp = self.device.type == "cuda" and amp_dtype != torch.float32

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

        log_metrics = bool(self.config.get("logging", False))
        peak2 = float(X.abs().max().item()) ** 2
        metrics_iters: list[int] = []
        metrics_mse: list[float] = []
        metrics_psnr: list[float] = []

        if log_metrics:
            with torch.no_grad():
                init_pred = self.model(self.coords).cpu().numpy().reshape(self.input_shape)
            init_pred = init_pred * scale + min_val
            X_img = X.cpu().numpy().reshape(self.input_shape)
            os.makedirs(output_dir, exist_ok=True)
            fig, axes = plt.subplots(1, 2, figsize=(8, 4))
            vmin, vmax = float(X_img.min()), float(X_img.max())
            axes[0].imshow(X_img, cmap="gray", vmin=vmin, vmax=vmax)
            axes[0].set_title("Original")
            axes[0].axis("off")
            axes[1].imshow(init_pred, cmap="gray", vmin=vmin, vmax=vmax)
            axes[1].set_title("Initial approximation")
            axes[1].axis("off")
            fig.tight_layout()
            plt.savefig(output_dir / "initial_approximation.svg")
            plt.close()


        print(
            f"Optimizing {self.config['n_gaussians']} 2D gaussian splats "
            f"on {values.numel()} points for {n_iters} iters "
            f"(device={self.device}, amp_dtype={amp_dtype})..."
        )
        t0 = time.perf_counter()
        pbar = tqdm(range(n_iters), mininterval=1.0)
        for it in pbar:
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                pred = self.model(self.coords)
                mse_norm = ((pred - values) ** 2).mean()
                loss = mse_norm + 0.001 * self.model.c.abs().mean()
            loss.backward()
            optim.step()
            if profile:
                prof.step()
            if log_metrics and (it + 1) % log_every == 0:
                mse_it = float(mse_norm.detach().item()) * (scale ** 2)
                psnr_it = 10 * log10(peak2 / mse_it) if mse_it > 0 else float("inf")
                metrics_iters.append(it + 1)
                metrics_mse.append(mse_it)
                metrics_psnr.append(psnr_it)
        t_fit = time.perf_counter() - t0
        if profile:
            prof.__exit__(None, None, None)
        print(f"Optimization took {t_fit:.1f}s  (final loss={loss.item():.6e})")

        with torch.no_grad():
            X_hat_norm = self.model(self.coords).cpu().numpy()
        X_hat = X_hat_norm * scale + min_val
        X_np = X.cpu().numpy().ravel()
        mse = float(np.mean((X_np - X_hat) ** 2))
        max_val = float(np.abs(X_np).max())
        psnr = 10 * log10(max_val ** 2 / mse) if mse > 0 else float("inf")
        eval_metrics = {"mse": mse, "psnr": psnr, "time": t_fit}
        train_metrics = {
            "loss": loss.item(),
            "time": t_fit,
        }

        os.makedirs(output_dir, exist_ok=True)

        if log_metrics and metrics_iters:
            fig, ax = plt.subplots()
            ax.set_xlabel("Iteration")
            ax.set_ylabel("PSNR (dB)", color="tab:red")
            ax.plot(metrics_iters, metrics_psnr, color="tab:red", label="PSNR")
            ax.tick_params(axis="y", labelcolor="tab:red")
            plt.title("Training PSNR")
            fig.tight_layout()
            plt.savefig(output_dir / "training_metrics.svg")
            plt.close()
            np.savez(
                output_dir / "training_metrics.npz",
                iters=np.array(metrics_iters),
                mse=np.array(metrics_mse),
                psnr=np.array(metrics_psnr),
            )

        m = self.compute_moments(X)
        print(
            f"Moments (normalized space):\n"
            f"  M0       base={m['base']['M0']:.6e}  rec={m['reconstructed']['M0']:.6e}  gauss={m['gaussian']['M0']:.6e}\n"
            f"  M1 ax0   base={m['base']['M1_axis0']:.6e}  rec={m['reconstructed']['M1_axis0']:.6e}  gauss={m['gaussian']['M1_axis0']:.6e}\n"
            f"  M1 ax1   base={m['base']['M1_axis1']:.6e}  rec={m['reconstructed']['M1_axis1']:.6e}  gauss={m['gaussian']['M1_axis1']:.6e}"
        )

        weights = compute_gaussian_weights(
            self.coords, self.model.mu, self.model.scale, self.model.c,
            self.boundary, self.model.pixel_size,
        )
        weights = weights.detach().cpu().numpy()

        with torch.no_grad():
            idx_weights = np.argsort(weights)
            X_np = X.cpu().numpy()
            peak2 = np.abs(X_np).max() ** 2
            X_rec = self.model(self.coords).detach().cpu().numpy().reshape(self.input_shape) * self.config["scale"] + self.config["min_val"]
            psnr_rec = [10 * log10(peak2 / np.mean((X_rec - X_np) ** 2))]
            for idx_weight in idx_weights:
                x = rasterize_gaussian(
                    self.coords,
                    self.model.mu[idx_weight],
                    self.model.scale[idx_weight],
                    self.model.c[idx_weight],
                    self.boundary,
                    self.model.pixel_size,
                )
                X_rec -= x.cpu().numpy().reshape(self.input_shape) * self.config["scale"]
                mse_rec = np.mean((X_rec - X_np) ** 2)
                psnr_rec.append(10 * log10(peak2 / mse_rec))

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

        plt.figure()
        plt.plot(np.arange(len(psnr_rec)-1, -1, -1), psnr_rec)
        plt.xlabel("Number of top-weighted gaussians included")
        plt.ylabel("PSNR of partial reconstruction (dB)")
        plt.title("PSNR of partial reconstructions vs number of gaussians")
        plt.grid()
        plt.tight_layout()
        plt.savefig(output_dir / "partial_reconstruction_psnr.svg")
        plt.close()

        gaussians_dir = output_dir / "gaussians_individual"
        os.makedirs(gaussians_dir, exist_ok=True)
        X_img = X.cpu().numpy().reshape(self.input_shape)
        H, W = self.input_shape
        mu_np = self.model.mu.detach().cpu().numpy()
        scale_np = self.model.scale.detach().cpu().numpy()

        def coord_to_pixel(v: float, size: int, mode: str) -> float:
            # symmetry: coord in [0, 1] -> pixel in [0, size]
            # else:     coord in [-1, 1] -> pixel in [0, size]
            return v * size if mode == "symmetry" else (v + 1.0) * size / 2.0

        def scale_to_pixel(v: float, size: int, mode: str) -> float:
            # gaussian "scale" is half-width in coord units; convert to pixels
            return v * size if mode == "symmetry" else v * size / 2.0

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
                    edgecolor="red",
                    facecolor="none",
                    linewidth=1.5,
                )
            )
            ax.set_title(
                f"weight idx={idx_weight}, scale=({s[0]:.4f}, {s[1]:.4f}) \n mu=({mu[0]:.4f}, {mu[1]:.4f}) c={self.model.c[idx_weight].item():.4f}"
            )
            plt.tight_layout()
            plt.savefig(gaussians_dir / f"gaussian_{idx_weight:04d}.png")
            plt.close()

        np.savez_compressed(
            output_dir / "gaussians.npz",
            mu=self.model.mu.detach().cpu().numpy(),
            scale=self.model.scale.detach().cpu().numpy(),
            c=self.model.c.detach().cpu().numpy(),
        )
        yaml.dump(self.config, open(output_dir / "config.yaml", "w"))

        return train_metrics, eval_metrics

    def compute_moments(self, X: Tensor) -> dict:
        """Order-0 (∫ f) and order-1 (∫ coord · f) moments of the field, in
        normalized space, evaluated three ways:
          - midpoint sum on the base tensor (weight = pixel center);
          - midpoint sum on the reconstructed tensor;
          - closed-form ∫_domain over all boundary images of each gaussian.
        """
        X_norm = (X.reshape(-1).to(self.device) - self.config["min_val"]) / self.config["scale"]

        pixel_size = self._pixel_size(self.input_shape)         # [2]
        pixel_area = (pixel_size[0] * pixel_size[1]).item()
        pixel_center = self.coords + 0.5 * pixel_size[None, :]  # [N, 2]

        def discrete(values: Tensor) -> dict:
            m0 = (values.sum() * pixel_area).item()
            m1 = (pixel_center * values[:, None]).sum(dim=0) * pixel_area  # [2]
            return {"M0": m0, "M1_axis0": m1[0].item(), "M1_axis1": m1[1].item()}

        base = discrete(X_norm)
        with torch.no_grad():
            X_hat_norm = self.model(self.coords)
        reconstructed = discrete(X_hat_norm)

        # Domain extent per axis (matches the coord remap done in _make_coords).
        a_y, b_y = (0.0, 1.0) if self.boundary[0] == "symmetry" else (-1.0, 1.0)
        a_x, b_x = (0.0, 1.0) if self.boundary[1] == "symmetry" else (-1.0, 1.0)

        images = gaussian_image_positions(self.model.mu.detach(), self.boundary)
        mu_all = torch.cat(images, dim=0)                                # [K*M, 2]
        c_all = self.model.c.detach().repeat(len(images))                # [K*M]
        scale_all = self.model.scale.detach().repeat(len(images), 1)     # [K*M, 2]

        def axis_int(mu: Tensor, sigma: Tensor, a: float, b: float) -> tuple[Tensor, Tensor]:
            # Returns (∫_a^b g, ∫_a^b y·g) for g(y) = exp(-0.5·((y-μ)/σ)²).
            za = (a - mu) / (sigma * SQRT2)
            zb = (b - mu) / (sigma * SQRT2)
            int_g = sigma * SQRT_PI_HALF * (torch.erf(zb) - torch.erf(za))
            exp_a = torch.exp(-0.5 * ((a - mu) / sigma) ** 2)
            exp_b = torch.exp(-0.5 * ((b - mu) / sigma) ** 2)
            int_yg = sigma * sigma * (exp_a - exp_b) + mu * int_g
            return int_g, int_yg

        Iy, IyY = axis_int(mu_all[:, 0], scale_all[:, 0], a_y, b_y)
        Ix, IxX = axis_int(mu_all[:, 1], scale_all[:, 1], a_x, b_x)

        gaussian = {
            "M0":       (c_all * Iy  * Ix ).sum().item(),
            "M1_axis0": (c_all * IyY * Ix ).sum().item(),
            "M1_axis1": (c_all * Iy  * IxX).sum().item(),
        }

        return {"base": base, "reconstructed": reconstructed, "gaussian": gaussian}

    def reconstruct(self, shape: tuple[int, ...]) -> Tensor:
        if self._model is None:
            raise RuntimeError("reconstruct() called before compress(); no fitted model in memory.")
        coords = self._make_coords(shape)
        with torch.no_grad():
            X_hat = self._model(coords)
        X_hat = X_hat * self.config["scale"] + self.config["min_val"]
        return X_hat.reshape(shape).cpu()
