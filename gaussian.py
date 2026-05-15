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


@torch.no_grad()
def compute_gaussian_weights(coords: Tensor, mu: Tensor, scale: Tensor, c: Tensor) -> Tensor:
    weights = torch.zeros(mu.shape[0], device=coords.device)  # [K]
    for k in range(mu.shape[0]):
        weights[k] = rasterize_gaussian(coords, mu[k], scale[k], c[k]).abs().sum()
    return weights


def rasterize_gaussian(coords: Tensor, mu: Tensor, scale: Tensor, c: Tensor) -> Tensor:
    mu = mu[None, :]          # [1, 2]
    scale = scale[None, :]    # [1, 2]

    diff = coords - mu  # [N, 2]
    dx, dy = diff[:, 0], diff[:, 1]  # [N]
    maha = (dx / scale[:, 0]) ** 2 + (dy / scale[:, 1]) ** 2
    return c * torch.exp(-0.5 * maha)


class GaussianSplats2D(nn.Module):
    def __init__(self, n_gaussians: int, coords: Tensor, values: Tensor, init_scale: float = 0.2):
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

    def forward(self, coords: Tensor) -> Tensor:
        # coords: [N, 2] -> [N]
        diff = (coords[:, None, :] - self.mu[None, :, :]) / self.scale[None, :, :]
        maha = (diff * diff).sum(-1)
        return (self.c[None, :] * torch.exp(-0.5 * maha)).sum(dim=1)


class GaussianSplattingCompressor:
    def __init__(self, config: dict, input_shape: tuple[int, ...]):
        self.config = config.copy()
        self.input_shape = input_shape
        self.device = torch.device(
            config.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.coords = get_coords(input_shape).to(self.device)
        self._model: GaussianSplats2D = None

    def _build_model(self, coords: Tensor, values: Tensor) -> None:
        if self._model is not None:
            return

        model = GaussianSplats2D(
            n_gaussians=int(self.config["n_gaussians"]),
            coords=coords,
            values=values,
            init_scale=float(self.config.get("init_scale", 0.2)),
        ).to(self.device)

        # Check if os is Linux
        if os.name == "posix":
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

        weights = compute_gaussian_weights(self.coords, self.model.mu, self.model.scale, self.model.c)
        weights = weights.detach().cpu().numpy()

        with torch.no_grad():
            idx_weights = np.argsort(weights)
            X_np = X.cpu().numpy()
            peak2 = np.abs(X_np).max() ** 2
            X_rec = self.model(self.coords).detach().cpu().numpy().reshape(self.input_shape) * self.config["scale"] + self.config["min_val"]
            psnr_rec = [10 * log10(peak2 / np.mean((X_rec - X_np) ** 2))]
            for idx_weight in idx_weights:
                x = rasterize_gaussian(self.coords, self.model.mu[idx_weight], self.model.scale[idx_weight], self.model.c[idx_weight])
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
        for idx_weight in idx_weights:
            idx_weight = int(idx_weight)
            mu = mu_np[idx_weight]
            s = scale_np[idx_weight]
            cy = (mu[0] + 1) * H / 2
            cx = (mu[1] + 1) * W / 2
            _, ax = plt.subplots()
            ax.imshow(X_img, cmap="gray")
            ax.add_patch(
                Ellipse(
                    (cx, cy),
                    width=2 * s[1] * W / 2,
                    height=2 * s[0] * H / 2,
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

    def reconstruct(self, shape: tuple[int, ...]) -> Tensor:
        if self._model is None:
            raise RuntimeError("reconstruct() called before compress(); no fitted model in memory.")
        coords = get_coords(shape).to(self.device)
        with torch.no_grad():
            X_hat = self._model(coords)
        X_hat = X_hat * self.config["scale"] + self.config["min_val"]
        return X_hat.reshape(shape).cpu()
