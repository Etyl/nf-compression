import torch
from torch import Tensor
import torch.nn as nn
from abc import ABC, abstractmethod
from math import prod
from tqdm import tqdm

from modules.layers import FinerLayer
from modules.sampler import UniformSampler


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


class NoiseEncoding(PositionalEncoder):
    def __init__(self, input_dim: int, config: dict):
        super().__init__()
        self.config = config
        self.input_dim = input_dim
        self.output_dim = config["positional_encoding"]["size"]
        self.n_layers = config["positional_encoding"]["n_layers"]
        layers = []
        layers.append(FinerLayer(self.input_dim, self.output_dim, is_first=True))
        for _ in range(self.n_layers-1):
            layers.append(FinerLayer(self.output_dim, self.output_dim))
        self.layers = nn.Sequential(*layers)
        self._pretrain()

    def _pretrain(self) -> None:
        output_shape = self.config["output_shape"]
        data_shape = self.config["data_shape"]
        decoders = [nn.Linear(self.output_dim, prod(output_shape)) for _ in range(10)]
        Y = 2*torch.random.random((10, *data_shape)) - 1

        sampler_config = self.config.copy()
        sampler_config["batch_size"] = sampler_config["batch_size"] // 10
        sampler = UniformSampler(Y, sampler_config)
        params = list(self.layers.parameters()) + [p for decoder in decoders for p in decoder.parameters()]
        optimizer = torch.optim.Adam(params, lr=1e-3)
        for _ in tqdm(range(1000), desc="Pretraining NoiseEncoding"):
            coords = sampler.sample()
            X_proj = self.layers(coords)
            loss = 0
            for decoder in decoders:
                Y_pred = decoder(X_proj)
                loss += ((Y_pred - Y.view(10, -1))**2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    def get_output_dim(self) -> int:
        return self.output_dim

    def forward(self, x: Tensor) -> Tensor:
        with torch.no_grad():
            return self.layers(x)


ENCODINGS: dict[str, PositionalEncoder] = {
    "fourrier": FourrierEncoding,
    "fourrier_gauss": FourrierGaussEncoding,
    "hashgrid": HashGridEncoding,
    "noise": NoiseEncoding
}
