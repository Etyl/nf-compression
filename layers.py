import torch
from torch import nn
from torch.nn import init
import math


class GateLayer(nn.Module):
    def __init__(self, in_features, out_features, gate_type):
        super().__init__()
        if gate_type == "sigmoid":
            gate_activation = nn.Sigmoid()
        elif gate_type == "hardsigmoid":
            gate_activation = nn.Hardsigmoid()
        elif gate_type == "linear":
            gate_activation = None
        else:
            raise ValueError(f"Unsupported gate type: {gate_type}")

        layers = [nn.Linear(in_features, out_features)]

        if gate_activation is not None:
            layers.append(gate_activation)

        self.gate = nn.Sequential(*layers)

    def forward(self, X):
        return self.gate(X)


class ReLULayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True, **kwargs):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, input):
        out = torch.nn.functional.relu(self.linear(input))
        return out


class GeLULayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True, **kwargs):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, input):
        out = torch.nn.functional.gelu(self.linear(input))
        return out


class SiLULayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True, **kwargs):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, input):
        out = torch.nn.functional.silu(self.linear(input))
        return out


def _init_weights(linear, omega=1, is_first=False):
    if hasattr(linear, "weight"):
        features_in = linear.weight.size(-1)
        if is_first:
            bound = 1 / features_in
        else:
            bound = math.sqrt(1 / features_in) / omega
        init.uniform_(linear.weight, -bound, bound)


def _init_bias(linear, fbs=None, is_first=True):
    if is_first and fbs is not None and hasattr(linear, "bias"):
        init.uniform_(linear.bias, -fbs, fbs)


class SineLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega=1):
        super().__init__()
        self.omega = omega
        self.is_first = is_first
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        _init_weights(self.linear, omega, is_first=is_first)

    def forward(self, input):
        out = torch.sin(self.omega * self.linear(input))
        return out


def finer_activation(x, omega):
    with torch.no_grad():
        alpha = torch.abs(x) + 1
    return torch.sin(omega * alpha * x)


class FinerLayer(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        is_first=False,
        omega=1,
        fbs=10,
    ):
        super().__init__()
        self.omega = omega
        self.linear = nn.Linear(in_features, out_features, bias=bias)

        # init weights
        _init_weights(self.linear, omega, is_first)
        _init_bias(self.linear, fbs, is_first)

    def forward(self, x):
        wx_b = self.linear(x)
        return finer_activation(wx_b, self.omega)


LAYERS: dict[str, nn.Module] = {
    "relu": ReLULayer,
    "silu": SiLULayer,
    "sine": SineLayer,
    "finer": FinerLayer,
    "gelu": GeLULayer,
}
