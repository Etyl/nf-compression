from numpy.typing import NDArray
import numpy as np
import pathlib
import h5py
import yaml
from tqdm import tqdm
import argparse
import gc

PHI = 0
N = 0

def get_files(file_config: dict, mu: int, n: int) -> list[pathlib.Path]:
    dir_path = pathlib.Path(file_config["5d_dir"])
    dir_path = dir_path / f"mu{mu:03d}"
    files = sorted(dir_path.glob("*.h5"))
    files = list(filter(lambda x: f"n{n}" in x.stem, files))
    return files


def load_tensor(path: pathlib.Path) -> NDArray:
    with h5py.File(path, "r") as f:
        return f["values"][:].astype(np.float32)


def reconstruct_tensor(tensors: list[NDArray]) -> NDArray:
    assert len(tensors) == 4, "Expected 4 tensors for 2x2 stitching"
    row1 = np.concatenate([tensors[2], tensors[3]], axis=-1)
    row2 = np.concatenate([tensors[0], tensors[1]], axis=-1)
    return np.concatenate([row1, row2], axis=-2)


def main(output_path: pathlib.Path):
    config_file_path = pathlib.Path(__file__).parent / "config_files.yml"
    config_file = yaml.safe_load(config_file_path.read_text())

    saved_tensor = np.empty((128, 64, 512, 256), dtype=np.float32)

    for mu in tqdm(range(64)):
        file_list = get_files(config_file, mu=mu, n=N)
        tensors = [load_tensor(path) for path in file_list]
        X = reconstruct_tensor(tensors)
        saved_tensor[:,mu, :, :] = X[:, PHI, :, :]
        gc.collect()

    np.save(output_path, saved_tensor)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reconstruct 5D tensor from 4D tensors")
    parser.add_argument(
        "--output",
        type=str,
        help="Path to save the reconstructed tensor",
        default="/data/parietal/store4/work/hvernina/gysela/dist_5d_phi0.npy",
    )

    args = parser.parse_args()
    output_path = pathlib.Path(args.output)

    main(output_path)
