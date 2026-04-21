import torch
from torch import Tensor
from math import prod, sqrt

from utils import get_coords, get_input_shape, get_target


class MultinomialSampler:
    def __init__(self, X: Tensor, config: dict):
        self.X = X
        self.config = config
        self.X_size = prod(X.shape)
        self.batch_size = self.config["batch_size"]
        self.block_size = 128

        self.sampling_type = self.config["sampling"]["type"]
        self.sampling_alpha = self.config["sampling"]["alpha"]
        self.sampling_method = self.config["sampling"]["method"]

        predict_dims = config["predict_dims"]
        self.coords = get_coords(X.shape, predict_dims).to(X)
        self.X_flat = X.flatten().unsqueeze(-1).to(X)

        self.weights = 10 * torch.ones(self.X_size).to(X)
        sampling_epsilon = self.config["sampling"]["eps"]
        self.sampling_size_uniform = round(self.batch_size * sampling_epsilon)
        self.sampling_size_weighted = self.batch_size - self.sampling_size_uniform


    @torch.no_grad()
    def sample(self) -> Tensor:
        # Since the data is large, we sample with replacement for performance
        idx_uniform = torch.randint(0, self.X_size, (self.sampling_size_uniform,), device=self.X_flat.device)

        block_samples = self.sampling_size_weighted // self.block_size
        weights_block = self.weights.view(self.block_size, -1)
        idx_block = torch.multinomial(weights_block, block_samples, replacement=True)
        idx_weighted = idx_block + torch.arange(0, block_samples * self.block_size, block_samples, device=self.X_flat.device).unsqueeze(1)
        idx_weighted = idx_weighted.flatten()

        self.idx = torch.cat([idx_uniform, idx_weighted])

        coords_batch = self.coords[self.idx]

        return coords_batch

    def compute_loss(self, X_pred: Tensor) -> Tensor:
        target = self.X_flat[self.idx]
        # Keep loss math in fp32 to avoid fp16 overflow/underflow in mining weights.
        diff = (X_pred.float() - target.float())
        dist = diff**2

        if self.sampling_type == "soft-mining":
            with torch.no_grad():
                q = diff.abs() + 1e-7
                q_alpha = torch.pow(q, self.sampling_alpha).clamp_min(1e-6)
                self.weights[self.idx] = q.squeeze().to(self.weights.dtype)
            dist = dist / q_alpha

        loss = dist.mean()
        return loss


class LMCSampler:
    def __init__(self, X: Tensor, config: dict):
        self.X = X
        self.config = config
        self.X_size = prod(X.shape)
        self.shape = X.shape
        self.batch_size = self.config["batch_size"]
        self.device = X.device

        self.sampling_type = self.config["sampling"]["type"]
        self.sampling_alpha = self.config["sampling"]["alpha"]
        self.a = 0.01
        self.b = 0.01

        self.grad_q = None
        self.coords = torch.rand((self.batch_size, len(self.shape)), device=self.device) * 2 - 1

    def sample(self) -> Tensor:
        if self.grad_q is None:
            self.coords = self.coords.detach().requires_grad_(True)
            return self.coords

        with torch.no_grad():
            noise = torch.randn_like(self.coords) * sqrt(self.b)
            self.coords = self.coords + self.a * self.grad_q + noise

            # take modulo to stay in the valid range
            for i in range(len(self.shape)):
                self.coords[:, i] = (self.coords[:, i] + 1) % 2 - 1

        self.coords = self.coords.detach().requires_grad_(True)
        return self.coords


    def compute_loss(self, X_pred: Tensor) -> Tensor:
        coords_int = ((self.coords + 1) * torch.tensor(self.shape, device=X_pred.device) / 2).floor().long()
        for i in range(len(self.shape)):
            assert (coords_int[:, i] >= 0).all() and (coords_int[:, i] < self.shape[i]).all(), f"Coords out of bounds: {coords_int[:, i].min()} to {coords_int[:, i].max()} with shape {self.shape[i]}"
        target = self.X[tuple(coords_int.t())]
        target = target.unsqueeze(-1)
        diff = (X_pred.float() - target.float())

        log_q = torch.log(diff.abs().clamp_min(1e-4))
        self.grad_q = torch.autograd.grad(log_q.sum(), self.coords, retain_graph=True)[0]

        dist = diff**2

        if self.sampling_type == "soft-mining":
            with torch.no_grad():
                q = diff.abs() + 1e-7
                q_alpha = torch.pow(q, self.sampling_alpha).clamp_min(1e-6)
            dist = dist / q_alpha

        loss = dist.mean()
        return loss


class UniformSampler:
    def __init__(self, X: Tensor, config: dict):
        self.X = X
        self.config = config
        self.X_size = prod(X.shape)
        self.shape = X.shape
        self.predict_dims = config["predict_dims"]
        self.input_shape = get_input_shape(self.shape, self.predict_dims)
        self.output_shape = [self.shape[k] for k in range(len(self.shape)) if k in self.predict_dims]
        self.batch_size = self.config["batch_size"]

        self.device = X.device
        self.X_target = get_target(X, self.predict_dims)

        self._input_shape_tensor = torch.tensor(self.input_shape, device=self.device, dtype=self.X.dtype).unsqueeze(0)
        self._multipliers = torch.tensor(
            [int(torch.prod(torch.tensor(self.input_shape[i+1:], dtype=torch.long))) for i in range(len(self.input_shape))],
            device=self.device,
            dtype=torch.long
        )

    @torch.no_grad()
    def sample(self) -> Tensor:
        self.idx = torch.empty((self.batch_size, len(self.input_shape)), dtype=torch.long, device=self.device)
        for i, dim in enumerate(self.input_shape):
            self.idx[:, i] = torch.randint(0, dim, (self.batch_size,), device=self.device)

        self.coords = self.idx / self._input_shape_tensor
        self.coords = self.coords * 2 - 1
        return self.coords

    def compute_loss(self, X_pred: Tensor) -> Tensor:
        flat_idx = (self.idx * self._multipliers).sum(dim=1)
        target = self.X_target[flat_idx]

        dist = (X_pred.float() - target.float())**2
        loss = dist.mean()
        return loss


class GDSampler:
    def __init__(self, X: Tensor, config: dict):
        self.X = X
        self.config = config
        self.shape = X.shape
        self.predict_dims = config["predict_dims"]

        self.device = X.device
        self.X_target = get_target(X, self.predict_dims).float()
        self.coords = get_coords(X.shape, self.predict_dims).to(X)

    @torch.no_grad()
    def sample(self) -> Tensor:
        return self.coords

    def compute_loss(self, X_pred: Tensor) -> Tensor:
        dist = (X_pred.float() - self.X_target)**2
        loss = dist.mean()
        return loss



SAMPLERS = {
    "multinomial": MultinomialSampler,
    "lmc": LMCSampler,
    "uniform": UniformSampler,
    "gd": GDSampler
}