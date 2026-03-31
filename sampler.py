import torch
from torch import Tensor
import torch.nn as nn
from math import prod

def get_coords(shape: tuple[int]) -> Tensor:
    coords = torch.cartesian_prod(*[2 * torch.arange(s).to(torch.float32) / s - 1 for s in shape])
    return coords

class Sampler:
    def __init__(self, X: Tensor, config: dict):
        self.X = X
        self.config = config
        self.X_size = prod(X.shape)
        batch_size = self.config["batch_size"]

        self.sampling_type = self.config["sampling"]["type"]
        self.sampling_alpha = self.config["sampling"]["alpha"]

        self.coords = get_coords(X.shape).to(X)
        self.X_flat = X.flatten().unsqueeze(-1).to(X)

        self.weights = 10 * torch.ones(self.X_size).to(X)
        sampling_epsilon = self.config["sampling"]["eps"]
        self.sampling_size_uniform = round(batch_size * sampling_epsilon)
        self.sampling_size_weighted = batch_size - self.sampling_size_uniform

    def sample(self) -> Tensor:
        # Since the data is large, we sample with replacement for performance
        idx_uniform = torch.randint(0, self.X_size, (self.sampling_size_uniform,), device=self.X_flat.device)
        idx_weighted = torch.multinomial(self.weights, self.sampling_size_weighted, replacement=True)
        self.idx = torch.cat([idx_uniform, idx_weighted])

        coords_batch = self.coords[self.idx]

        return coords_batch

    def compute_loss(self, X_pred: Tensor) -> Tensor:
        target = self.X_flat[self.idx]
        dist = (X_pred - target)**2

        if self.sampling_type == "soft-mining":
            with torch.no_grad():
                q = (X_pred - target).abs() + 1e-7
                q_alpha = torch.pow(q, self.sampling_alpha)
                self.weights[self.idx] = q.squeeze()
            dist = dist / q_alpha

        loss = dist.mean()
        return loss