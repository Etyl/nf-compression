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


class HashGridEncoding(PositionalEncoder):
    def __init__(self, input_dim: int, config: dict):
        super().__init__()
        import tinycudann as tcnn
        self.input_dim = input_dim
        self.n_levels = 16
        self.n_features = 2
        self.encoder = tcnn.Encoding(
            n_input_dims=input_dim,
            encoding_config={
                "otype": "HashGrid",
                "n_levels": self.n_levels,
                "n_features_per_level": self.n_features,
                "log2_hashmap_size": 21,
                "base_resolution": 32,
                "per_level_scale": 2.0,
                "fixed_point_pos": False
            }
        )

    def get_output_dim(self) -> int:
        return self.n_levels * self.n_features

    def forward(self, x: Tensor) -> Tensor:
        return self.encoder(x)


ENCODINGS: dict[str, PositionalEncoder] = {
    "fourrier": FourrierEncoding,
    "fourrier_gauss": FourrierGaussEncoding,
    "hashgrid": HashGridEncoding,
}
