import torch
from torch import Tensor


def get_coords(shape: tuple[int], predict_dims: list[int] = None) -> Tensor:
    if predict_dims is None:
        predict_dims = []
    input_shape = [shape[k] for k in range(len(shape)) if k not in predict_dims]
    coords = torch.cartesian_prod(*[2 * torch.arange(s).to(torch.float32) / s - 1 for s in input_shape])
    if coords.dim() == 1:
        coords = coords.unsqueeze(1)
    return coords


def get_input_shape(shape: tuple[int], predict_dims: list[int]) -> list[int]:
    return [shape[k] for k in range(len(shape)) if k not in predict_dims]


def get_target(X: Tensor, predict_dims: list[int]) -> Tensor:
    shape = X.shape
    input_dims = [k for k in range(len(shape)) if k not in predict_dims]
    X_target = X.permute(*(input_dims + predict_dims))
    output_dim = [shape[k] for k in predict_dims] if len(predict_dims) > 0 else [1]
    X_target = X_target.reshape(*([-1] + output_dim)).to(X)
    return X_target