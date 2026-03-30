from collections import defaultdict
import torch
from torch import Tensor
from tqdm import tqdm
import time
import yaml
import pathlib
import os
from torch.profiler import profiler
from math import prod, log10
import numpy as np

from layers import LAYERS
from pos_encodings import ENCODINGS


def get_coords(shape: tuple[int]) -> Tensor:
    coords = torch.cartesian_prod(*[2 * torch.arange(s).to(torch.float32) / s - 1 for s in shape])
    return coords

def get_dtype(dtype_str: str) -> torch.dtype:
    if dtype_str == "float32":
        return torch.float32
    elif dtype_str == "bfloat16":
        return torch.bfloat16
    elif dtype_str == "float16":
        return torch.float16
    else:
        raise ValueError(f"Unsupported dtype: {dtype_str}")


class NFCompressor:
    def __init__(self, config: dict, input_shape: tuple[int]):
        self.config: dict = config
        self.model: torch.nn.Module = self._get_model(len(input_shape))

    def _get_model(self, dim: int) -> torch.nn.Module:
        hidden_dim = self.config["model"]["hidden_dim"]
        n_layers = self.config["model"]["n_layers"]
        layers = []

        encoding = self.config["positional_encoding"]["type"]
        if encoding in ENCODINGS:
            encoding_layer = ENCODINGS[encoding](dim, self.config)
            layers.append(encoding_layer)
            dim = encoding_layer.get_output_dim()

        layers.append(LAYERS[self.config["model"]["activation"]](dim, hidden_dim, is_first=True))
        for _ in range(n_layers - 2):
            layers.append(LAYERS[self.config["model"]["activation"]](hidden_dim, hidden_dim))
        layers.append(torch.nn.Linear(hidden_dim, 1))
        model = torch.nn.Sequential(*layers)
        return model

    def _eval(self, X_flat: Tensor, coords: Tensor, batch_size: int) -> dict:
        self.model.eval()
        criterion = torch.nn.MSELoss()
        total_loss = 0.0
        max_val = 0.0

        device_type = X_flat.device.type
        use_amp = device_type in ['cuda', 'xpu']

        with torch.no_grad(), torch.autocast(device_type=device_type, enabled=use_amp):
            for k in range(0, X_flat.size(0), batch_size):
                coords_batch = coords[k:k+batch_size]
                target = X_flat[k:k+batch_size]
                output = self.model(coords_batch)
                loss = criterion(output, target)
                total_loss += loss.item() * coords_batch.size(0)
                max_val = max(max_val, target.abs().max().item())

        mse = total_loss / X_flat.size(0)
        psnr = 10 * log10(max_val**2 / mse) if mse > 0 else float("inf")
        return {"mse": mse, "psnr": psnr}

    def compress(self, X: Tensor, output_dir: pathlib.Path) -> torch.nn.Module:
        profile = self.config.get("profile", False)
        dtype = get_dtype(self.config["dtype"])
        optim = torch.optim.Adam(self.model.parameters(), lr=float(self.config["optim"]["lr"]))
        X_size = prod(X.shape)
        n_epochs = self.config["epochs"]
        batch_size = self.config["batch_size"]
        total_steps = n_epochs * (X_size // batch_size + 1)
        metrics = defaultdict(list)
        sampling_strategy = self.config["sampling"]["type"]
        sampling_alpha = self.config["sampling"].get("alpha", 0.7)

        self.model = self.model.to(X.device)
        coords = get_coords(X.shape).to(X)
        X_flat = X.flatten().unsqueeze(-1).to(X)

        # Sampling
        weights = 10 * torch.ones(X_size).to(X)
        sampling_epsilon = self.config["sampling"]["eps"]
        sampling_size_uniform = round(batch_size * sampling_epsilon)
        sampling_size_weighted = batch_size - sampling_size_uniform

        # Preconditioning
        use_preconditioning = self.config["preconditioning"]["use"]
        preconditioning_sigma = self.config["preconditioning"]["sigma"]
        preconditioning_gamma = self.config["preconditioning"]["gamma"]
        preconditioning_warmup = self.config["preconditioning"]["warmup"]

        eval_metrics = defaultdict(list)
        t0 = time.perf_counter()
        progress = tqdm(total=total_steps, desc="Training", unit="batches")
        progress.update(0)
        self.model.train()

        device_type = X.device.type
        use_amp = device_type in ['cuda', 'xpu']
        scaler = torch.amp.GradScaler(device=device_type, enabled=use_amp)

        if profile:
            prof = profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA],
            schedule=profiler.schedule(wait=1, warmup=1, active=1),
            on_trace_ready=profiler.tensorboard_trace_handler("./log"),
            record_shapes=True,
            with_stack=True,
            )
            prof.__enter__()

        for epoch in range(n_epochs):
            for k in range(0, X_size, batch_size):
                # Since the data is large, we sample with replacement for performance
                idx_uniform = torch.randint(0, X_size, (sampling_size_uniform,), device=X.device)
                idx_weighted = torch.multinomial(weights, sampling_size_weighted, replacement=True)
                idx = torch.cat([idx_uniform, idx_weighted])

                coords_batch = coords[idx]
                target = X_flat[idx]

                if use_preconditioning:
                    coords_batch = coords_batch + preconditioning_sigma * torch.randn_like(coords_batch)

                    if epoch >= preconditioning_warmup:
                        preconditioning_sigma *= preconditioning_gamma

                optim.zero_grad()

                with torch.autocast(device_type=device_type, dtype=dtype, enabled=use_amp):
                    output = self.model(coords_batch)
                    dist = (output - target)**2

                    if sampling_strategy == "soft-mining":
                        with torch.no_grad():
                            q = (output - target).abs() + 1e-7
                            q_alpha = torch.pow(q, sampling_alpha)
                        dist = dist / q_alpha

                    loss = dist.mean()

                # Scaled Backward Pass and Optimizer Step
                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()

                if sampling_strategy == "soft-mining":
                    with torch.no_grad():
                        weights[idx] = q.squeeze()

                if profile:
                    prof.step()

                metrics["loss"].append(loss.detach())
                metrics["time"].append(time.perf_counter() - t0)
                progress.update()

            if self.config.get("logging", False):
                eval_metrics_epoch = self._eval(X_flat, coords, batch_size)
                eval_metrics["mse"].append(eval_metrics_epoch["mse"])
                eval_metrics["psnr"].append(eval_metrics_epoch["psnr"])

        progress.close()
        if profile:
            prof.__exit__(None, None, None)

        # Save model weights and config
        os.makedirs(output_dir, exist_ok=True)
        state_dict = self.model.state_dict()
        params = [p.detach().cpu().numpy() for p in state_dict.values()]
        np.savez_compressed(output_dir / "weights.npz", *params)
        yaml.dump(self.config, open(output_dir / "config.yaml", "w"))

        if not self.config.get("logging", False):
            eval_metrics = self._eval(X_flat, coords, batch_size)
            for key, metric in eval_metrics.items():
                eval_metrics[key] = [metric]

        for key, metric in metrics.items():
            metrics[key] = [m.item() if isinstance(m, torch.Tensor) else m for m in metric]

        return metrics, eval_metrics