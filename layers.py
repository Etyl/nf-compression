import torch
from torch import nn
from torch.nn import init
import numpy as np
import math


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


class GeLULayerLR(nn.Module):
    def __init__(self, in_features, out_features, bias=True, lr_ratio=0.1, **kwargs):
        super().__init__()
        lr_dim = max(int(out_features * lr_ratio), 1)
        self.U = nn.Linear(in_features, lr_dim, bias=False)
        self.V = nn.Linear(lr_dim, out_features, bias=bias)

    def forward(self, input):
        out = torch.nn.functional.gelu(self.V(self.U(input)))
        return out


class SiLULayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True, **kwargs):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)

    def forward(self, input):
        out = torch.nn.functional.silu(self.linear(input))
        return out


def init_weights(m, omega=1, c=1, is_first=False):  # Default: Pytorch initialization
    if hasattr(m, "weight"):
        fan_in = m.weight.size(-1)
        if is_first:
            bound = 1 / fan_in  # SIREN
        else:
            bound = math.sqrt(c / fan_in) / omega
        init.uniform_(m.weight, -bound, bound)


def init_weights_kaiming(m):
    if hasattr(m, "weight"):
        init.kaiming_normal_(m.weight, a=0.0, nonlinearity="relu", mode="fan_in")


def init_bias(m, k):
    if hasattr(m, "bias"):
        init.uniform_(m.bias, -k, k)


def init_weights_cond(init_method, linear, omega=1, c=1, is_first=False):
    init_method = init_method.lower()
    if init_method == "sine":
        init_weights(linear, omega, 6, is_first)  # SIREN initialization
    ## Default: Pytorch initialization


def init_bias_cond(linear, fbs=None, is_first=True):
    if is_first and fbs is not None:
        init_bias(linear, fbs)
    ## Default: Pytorch initialization


class SineLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=1):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features, 1 / self.in_features)
            else:
                self.linear.weight.uniform_(
                    -np.sqrt(6 / self.in_features) / self.omega_0,
                    np.sqrt(6 / self.in_features) / self.omega_0,
                )

    def forward(self, input):
        out = torch.sin(self.omega_0 * self.linear(input))
        return out


def generate_alpha(x):
    with torch.no_grad():
        return torch.abs(x) + 1


def finer_activation(x, omega=1):
    return torch.sin(omega * generate_alpha(x) * x)


class FinerLayer(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        bias=True,
        omega=1,
        is_first=False,
        init_method="sine",
        init_gain=1,
        fbs=10,
        hbs=None,
        alphaType=None,
        alphaReqGrad=False,
        gate="none"
    ):
        super().__init__()
        self.gate = gate
        self.omega = omega
        self.alphaType = alphaType
        self.alphaReqGrad = alphaReqGrad
        self.linear = nn.Linear(in_features, out_features, bias=bias)

        # init weights
        init_weights_cond(init_method, self.linear, omega, init_gain, is_first)
        # init bias
        init_bias_cond(self.linear, fbs, is_first)

        # TODO refactor this outside for other activation functions
        if gate == "sigmoid":
            self.linear_gate = nn.Sequential(
                nn.Linear(in_features, out_features, bias=bias),
                nn.Sigmoid()
            )
        elif gate == "hardsigmoid":
            self.linear_gate = nn.Sequential(
                nn.Linear(in_features, out_features, bias=bias),
                nn.Hardsigmoid()
            )
        elif gate == "linear":
            self.linear_gate = nn.Linear(in_features, out_features, bias=bias)
        elif gate == "none":
            self.linear_gate = None
        else:
            raise ValueError(f"Unsupported gate type: {gate}")

    def forward(self, x):
        wx_b = self.linear(x)
        wx_b = finer_activation(wx_b, self.omega)
        if self.linear_gate is not None:
            gate = torch.sigmoid(self.linear_gate(x))
            wx_b = wx_b * gate
        return wx_b


LAYERS: dict[str, nn.Module] = {
    "relu": ReLULayer,
    "silu": SiLULayer,
    "sine": SineLayer,
    "finer": FinerLayer,
    "gelu": GeLULayer,
    "gelu-lr": GeLULayerLR,
}