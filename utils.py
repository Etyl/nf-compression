import torch
from torch import Tensor


def get_coords(shape: tuple[int]) -> Tensor:
    coords = torch.cartesian_prod(*[2 * torch.arange(s).to(torch.float32) / s - 1 for s in shape])
    return coords
