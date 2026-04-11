import torch
import yaml
from pathlib import Path
import h5py
from tqdm import tqdm

file_config = yaml.safe_load(Path("config_files.yml").read_text())

dir_path = Path(file_config["5d_dir"])
dir_path = dir_path / "mu000"
files = sorted(dir_path.glob("*.h5"))
files = list(filter(lambda x: "n1" in x.stem, files))

def load_tensor(path: Path) -> torch.Tensor:
    with h5py.File(path, "r") as f:
        return torch.from_numpy(f["values"][:]).to(torch.float32)

tensors = [load_tensor(path) for path in files]


import torch
import itertools

def boundary_diff(tensor):
    """
    Compute how 'bad' the seams are along the stitching boundaries.
    Lower = smoother = better.
    """
    diff = 0.0

    dim = tensor.shape[-1]
    diff += torch.mean(torch.abs(tensor[..., :, dim//2-1] - tensor[..., :, dim//2]))

    dim = tensor.shape[-2]
    diff += torch.mean(torch.abs(tensor[..., dim//2-1, :] - tensor[..., dim//2, :]))

    return diff.item()


def try_recompose(order):
    A, B, C, D = order
    try:
        row1 = torch.cat([A, B], dim=-1)
        row2 = torch.cat([C, D], dim=-1)
        return torch.cat([row1, row2], dim=-2)
    except RuntimeError:
        return None


def find_best_arrangement(tensors):
    best_score = float("inf")
    best_tensor = None
    best_perm = None

    total_perms = list(itertools.permutations(range(4)))
    for perm in tqdm(total_perms):
        tensors_perm = [tensors[i] for i in perm]
        out = try_recompose(tensors_perm)
        if out is None:
            continue

        score = boundary_diff(out)

        if score < best_score:
            best_score = score
            best_tensor = out
            best_perm = perm

    return best_tensor, best_perm, best_score


best_tensor, best_perm, best_score = find_best_arrangement(tensors)

print("Best score:", best_score)
print("Best permutation:", best_perm)
