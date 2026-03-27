import torch
from torch import Tensor
import torch.nn as nn
from abc import ABC, abstractmethod


class PositionalEncoder(nn.Module, ABC):
    @abstractmethod
    def get_output_dim(self) -> int:
        pass


class FourrierEncoding(PositionalEncoder):
    def __init__(self, input_dim: int, config: dict):
        super().__init__()
        self.input_dim = input_dim

    def get_output_dim(self) -> int:
        return 2 * self.input_dim

    def forward(self, x: Tensor) -> Tensor:
        x_proj = (2.*torch.pi*x)
        x_proj = torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)
        return x_proj


class FourrierGaussEncoding(PositionalEncoder):
    def __init__(self, input_dim: int, config: dict):
        super().__init__()
        self.input_dim = input_dim
        self.num_frequencies = config["positional_encoding"]["size"]
        sigma = config["positional_encoding"]["sigma"]
        B = sigma * torch.randn(self.num_frequencies, input_dim)
        self.register_buffer("B", B.T)

    def get_output_dim(self) -> int:
        return 2 * self.num_frequencies * self.input_dim

    def forward(self, x: Tensor) -> Tensor:
        x_proj = (2.*torch.pi*x) @ self.B
        return torch.cat([torch.sin(x_proj), torch.cos(x_proj)], dim=-1)


ENCODINGS: dict[str, PositionalEncoder] = {
    "fourrier": FourrierEncoding,
    "fourrier_gauss": FourrierGaussEncoding,
}
