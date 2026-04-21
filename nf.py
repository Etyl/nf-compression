from collections import defaultdict
import torch
from torch import Tensor
from torch import nn
from torch.optim.lr_scheduler import SequentialLR, ConstantLR, LinearLR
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
from sampler import SAMPLERS
from utils import get_coords, get_input_shape, get_target
from clipper import QuantileClipper


def get_dtype(dtype_str: str) -> torch.dtype:
    if dtype_str == "float32":
        return torch.float32
    elif dtype_str == "bfloat16":
        return torch.bfloat16
    elif dtype_str == "float16":
        return torch.float16
    else:
        raise ValueError(f"Unsupported dtype: {dtype_str}")


class NeuralField(nn.Module):
    def __init__(self, config: dict, input_shape: tuple[int]):
        super().__init__()
        self.config: dict = config
        hidden_dim = self.config["model"]["hidden_dim"]
        n_layers = self.config["model"]["n_layers"]
        predict_dims = self.config["predict_dims"]
        if len(predict_dims) == 0:
            output_dim = 1
        else:
            output_dim = prod([input_shape[k] for k in predict_dims])
        input_dim = len(input_shape) - len(predict_dims)
        layers = []

        encoding = self.config["positional_encoding"]["type"]
        if encoding in ENCODINGS:
            encoding_layer = ENCODINGS[encoding](input_dim, self.config)
            layers.append(encoding_layer)
            output_dim = encoding_layer.get_output_dim()

        gate_type = self.config["model"]["gate"]

        layers.append(LAYERS[self.config["model"]["activation"]](input_dim, hidden_dim, is_first=True))
        for _ in range(n_layers - 2):
            layers.append(LAYERS[self.config["model"]["activation"]](hidden_dim, hidden_dim))

        self.layers = nn.ModuleList(layers)

        if gate_type == "none":
            self.gates = None
        else:
            gates = []
            if gate_type == "sigmoid":
                gate_activation = nn.Sigmoid()
            elif gate_type == "hardsigmoid":
                gate_activation = nn.Hardsigmoid()
            elif gate_type == "linear":
                gate_activation = None
            else:
                raise ValueError(f"Unsupported gate type: {gate_type}")
            gates.append(
                nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    gate_activation
                ) if gate_activation is not None else nn.Linear(input_dim, hidden_dim)
            )
            for _ in range(n_layers - 2):
                gates.append(
                    nn.Sequential(
                        nn.Linear(hidden_dim, hidden_dim),
                        gate_activation
                    ) if gate_activation is not None else nn.Linear(hidden_dim, hidden_dim)
                )
            self.gates = nn.ModuleList(gates)

        self.final_layer = torch.nn.Linear(hidden_dim, output_dim)

    def forward(self, x: Tensor, return_features: bool = False) -> Tensor:
        features = []
        for k in range(len(self.layers)):
            if self.gates is None:
                x = self.layers[k](x)
            else:
                x = self.layers[k](x) * self.gates[k](x)

            if return_features:
                features.append(x)

        if return_features:
            return self.final_layer(x), features
        else:
            return self.final_layer(x)



class NFCompressor:
    def __init__(self, config: dict, input_shape: tuple[int]):
        self.config: dict = config
        self.model: NeuralField = NeuralField(config, input_shape)

    def _eval(self, X: Tensor, batch_size: int) -> dict:
        if not hasattr(self, "coords"):
            predict_dims = self.config["predict_dims"]
            self.coords = get_coords(X.shape, predict_dims)

        X_target = get_target(X, self.config["predict_dims"])

        self.model.eval()
        criterion = torch.nn.MSELoss()
        total_loss = 0.0
        max_val = 0.0

        device_type = X_target.device.type
        use_amp = device_type in ['cuda', 'xpu']

        with torch.no_grad(), torch.autocast(device_type=device_type, enabled=use_amp):
            for k in range(0, X_target.size(0), batch_size):
                coords_batch = self.coords[k:k+batch_size].to(X.device)
                target = X_target[k:k+batch_size]
                output = self.model(coords_batch)
                loss = criterion(output, target)
                total_loss += loss.item() * coords_batch.size(0)
                max_val = max(max_val, target.abs().max().item())

        mse = total_loss / X_target.size(0)
        psnr = 10 * log10(max_val**2 / mse) if mse > 0 else float("inf")
        return {"mse": mse, "psnr": psnr}

    def reconstruct(self, input_shape: tuple[int], batch_size: int = None) -> Tensor:
        if not hasattr(self, "coords"):
            predict_dims = self.config["predict_dims"]
            self.coords = get_coords(input_shape, predict_dims)

        if batch_size is None:
            batch_size = self.config["batch_size"]
            if batch_size <= 0:
                batch_size = self.coords.shape[0]

        device = self.model.parameters().__next__().device
        output_shape = [self.coords.shape[0]]
        if len(self.config["predict_dims"]) > 0:
            pred_dim = prod([input_shape[k] for k in self.config["predict_dims"]])
            output_shape = output_shape + [pred_dim]
        X_hat = torch.zeros(output_shape).to(device)
        use_amp = device.type in ['cuda', 'xpu']

        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=use_amp):
            for k in range(0, self.coords.shape[0], batch_size):
                coords_batch = self.coords[k:k+batch_size].to(device)
                X_hat[k:k+batch_size] = self.model(coords_batch).squeeze()

        return X_hat.reshape(input_shape)

    def compress(self, X: Tensor, output_dir: pathlib.Path) -> torch.nn.Module:
        profile = self.config.get("profile", False)
        logging = self.config.get("logging", False)
        dtype = get_dtype(self.config["dtype"])
        input_shape = get_input_shape(X.shape, self.config["predict_dims"])
        self.input_shape = input_shape
        input_size = prod(input_shape)
        n_epochs = self.config["epochs"]
        batch_size = self.config["batch_size"]
        if batch_size <= 0:
            batch_size = input_size
            steps_per_epoch = 1
        else:
            steps_per_epoch = (input_size // batch_size + 1)
        total_steps = n_epochs * steps_per_epoch

        self.model = self.model.to(X.device)
        optim = torch.optim.Adam(
            self.model.parameters(),
            lr=float(self.config["optim"]["lr"]),
            eps=float(self.config["optim"]["eps"])
        )
        lr_scheduler = None
        lr_scheduler_method = self.config["optim"]["scheduler"]["method"]
        lr_warmup_steps = self.config["optim"]["scheduler"]["warmup_epochs"] * steps_per_epoch
        lr_decay_steps = total_steps - lr_warmup_steps
        if lr_scheduler_method == "linear":
            lr_scheduler = SequentialLR(
                optim,
                schedulers=[
                    ConstantLR(optim, factor=self.config["optim"]["scheduler"]["start_factor"], total_iters=lr_warmup_steps),
                    LinearLR(
                        optim,
                        start_factor=self.config["optim"]["scheduler"]["start_factor"],
                        end_factor=self.config["optim"]["scheduler"]["end_factor"],
                        total_iters=lr_decay_steps
                    )
                ],
                milestones=[lr_warmup_steps]
            )

        clipping_method = self.config["clipping"]["method"]
        if clipping_method == "none":
            clipper = None
        elif clipping_method == "value":
            clipper = None
            clipping_value = self.config["clipping"]["value"]
        elif clipping_method == "quantile":
            clipper = QuantileClipper(
                self.model.parameters(),
                quantile=self.config["clipping"]["quantile"],
                history_length=self.config["clipping"]["history_length"]
            )
        else:
            raise ValueError(f"Unsupported clipping method: {clipping_method}")

        # Sampling
        sampling_method = self.config["sampling"]["method"]
        if sampling_method not in SAMPLERS:
            raise ValueError(f"Unsupported sampling method: {sampling_method}")
        if batch_size >= input_size:
            sampling_method = "gd"
        sampler = SAMPLERS[sampling_method](X, self.config)

        # Preconditioning
        use_preconditioning = self.config["preconditioning"]["use"]
        preconditioning_sigma = self.config["preconditioning"]["sigma"]
        preconditioning_end = total_steps // 3

        metrics = defaultdict(list)
        eval_metrics = defaultdict(list)
        t0 = time.perf_counter()
        progress = tqdm(total=total_steps, desc="Training", unit="batches", mininterval=0.5)
        progress.update(0)
        self.model.train()

        device_type = X.device.type
        use_amp = device_type in ['cuda', 'xpu'] and dtype in [torch.float16, torch.bfloat16]
        use_grad_scaler = use_amp and dtype == torch.float16 and self.config["gradient_scaling"]
        scaler = torch.amp.GradScaler(device=device_type, enabled=use_grad_scaler)

        if profile:
            prof = profiler.profile(
                activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA],
                schedule=profiler.schedule(wait=1, warmup=1, active=1),
                on_trace_ready=profiler.tensorboard_trace_handler("./log"),
                record_shapes=False,
                with_stack=True,
            )
            prof.__enter__()

        current_step = 0
        for epoch in range(n_epochs):
            for k in range(0, input_size, batch_size):
                coords_batch = sampler.sample()

                if use_preconditioning and current_step < preconditioning_end:
                    preconditioning_sigma *= 0.98
                    coords_batch = coords_batch + preconditioning_sigma * torch.randn_like(coords_batch)

                optim.zero_grad(set_to_none=True)

                with torch.autocast(device_type=device_type, dtype=dtype, enabled=use_amp):
                    output = self.model(coords_batch)
                    loss = sampler.compute_loss(output)

                scaler.scale(loss).backward()
                scaler.unscale_(optim)

                if clipper is not None:
                    clipper.step()
                elif clipping_method == "value":
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=clipping_value)

                prev_scale = scaler.get_scale()
                scaler.step(optim)
                scaler.update()
                optimizer_stepped = (not use_grad_scaler) or (scaler.get_scale() >= prev_scale)
                if lr_scheduler is not None and optimizer_stepped:
                    lr_scheduler.step()

                if profile:
                    prof.step()

                if logging:
                    grad_norm = torch.sqrt(sum(p.grad.detach().float().norm()**2 for p in self.model.parameters() if p.grad is not None))
                    metrics["grad_norm"].append(grad_norm)

                metrics["loss"].append(loss.detach())
                metrics["time"].append(time.perf_counter() - t0)
                progress.update()

            if logging:
                # TODO refactor this
                eval_metrics_epoch = self._eval(X, batch_size)
                eval_metrics["mse"].append(eval_metrics_epoch["mse"])
                eval_metrics["psnr"].append(eval_metrics_epoch["psnr"])

        progress.close()
        if profile:
            prof.__exit__(None, None, None)

        # Save model weights and config
        os.makedirs(output_dir, exist_ok=True)
        state_dict = self.model.to("cpu").state_dict()
        params = [p.detach().numpy() for p in state_dict.values()]
        torch.save(state_dict, output_dir / "model.pt")
        np.savez_compressed(output_dir / "weights.npz", *params)
        yaml.dump(self.config, open(output_dir / "config.yaml", "w"))
        self.model = self.model.to(X.device)

        if not self.config.get("logging", False):
            # TODO refactor this
            eval_metrics = self._eval(X, batch_size)
            for key, metric in eval_metrics.items():
                eval_metrics[key] = [metric]

        for key, metric in metrics.items():
            metrics[key] = [m.item() if isinstance(m, torch.Tensor) else m for m in metric]

        return metrics, eval_metrics
