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
from sampler import Sampler
from scheduler import AdaptiveLRScheduler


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
        logging = self.config.get("logging", False)
        dtype = get_dtype(self.config["dtype"])
        X_size = prod(X.shape)
        n_epochs = self.config["epochs"]
        batch_size = self.config["batch_size"]
        total_steps = n_epochs * (X_size // batch_size + 1)


        self.model = self.model.to(X.device)
        optim = torch.optim.Adam(self.model.parameters(), lr=float(self.config["optim"]["lr"]))

        scheduler_type = self.config["scheduler"]["type"]
        if scheduler_type == "none":
            lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lambda epoch: 1.0)
        elif scheduler_type == "cosine-similarity":
            lr_scheduler = AdaptiveLRScheduler(optim)
        else:
            raise ValueError(f"Unsupported scheduler type: {scheduler_type}")

        # Sampling
        sampler = Sampler(X, self.config)

        # Preconditioning
        use_preconditioning = self.config["preconditioning"]["use"]
        preconditioning_sigma = self.config["preconditioning"]["sigma"]
        preconditioning_gamma = self.config["preconditioning"]["gamma"]
        preconditioning_warmup = self.config["preconditioning"]["warmup"]

        metrics = defaultdict(list)
        eval_metrics = defaultdict(list)
        t0 = time.perf_counter()
        progress = tqdm(total=total_steps, desc="Training", unit="batches")
        progress.update(0)
        self.model.train()

        device_type = X.device.type
        use_amp = device_type in ['cuda', 'xpu'] and dtype in [torch.float16, torch.bfloat16]
        use_grad_scaler = use_amp and dtype == torch.float16 and self.config["gradient_scaling"]
        scaler = torch.amp.GradScaler(device=device_type, enabled=use_grad_scaler)
        max_grad_norm = float(self.config.get("max_grad_norm", 0.0))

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
                coords_batch = sampler.sample()

                if use_preconditioning:
                    coords_batch = coords_batch + preconditioning_sigma * torch.randn_like(coords_batch)

                    if epoch >= preconditioning_warmup:
                        preconditioning_sigma *= preconditioning_gamma

                optim.zero_grad(set_to_none=True)

                with torch.autocast(device_type=device_type, dtype=dtype, enabled=use_amp):
                    output = self.model(coords_batch)
                    loss = sampler.compute_loss(output)

                # Scaled backward pass. Unscale before any gradient-dependent logic.
                scale_before = scaler.get_scale() if scaler.is_enabled() else None
                scaler.scale(loss).backward()
                scaler.unscale_(optim)

                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)

                # Step optimizer via scaler.
                scaler.step(optim)
                scaler.update()

                # Only advance the adaptive scheduler when optimizer step was not skipped.
                if scaler.is_enabled():
                    scale_after = scaler.get_scale()
                    if scale_after >= scale_before:
                        lr_scheduler.step()
                else:
                    lr_scheduler.step()

                if profile:
                    prof.step()

                metrics["loss"].append(loss.detach())
                metrics["time"].append(time.perf_counter() - t0)
                metrics["lr"].append(lr_scheduler.get_last_lr()[0])
                progress.update()

            if logging:
                # TODO refactor this
                eval_metrics_epoch = self._eval(sampler.X_flat, sampler.coords, batch_size)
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
            # TODO refactor this
            eval_metrics = self._eval(sampler.X_flat, sampler.coords, batch_size)
            for key, metric in eval_metrics.items():
                eval_metrics[key] = [metric]

        for key, metric in metrics.items():
            metrics[key] = [m.item() if isinstance(m, torch.Tensor) else m for m in metric]

        return metrics, eval_metrics
