import argparse
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import yaml
import random


def load_config() -> dict:
    config_path = pathlib.Path(__file__).parent / "config_files.yml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_spatial_indices(shape: tuple[int, ...], idx2: int | None, idx3: int | None) -> tuple[int, int]:
    if len(shape) != 4:
        raise ValueError(f"Expected a 4D tensor, found shape {shape}")

    max_idx2 = shape[2] - 1
    max_idx3 = shape[3] - 1

    idx2 = random.randint(0, max_idx2) if idx2 is None else idx2
    idx3 = random.randint(0, max_idx3) if idx3 is None else idx3

    if not 0 <= idx2 <= max_idx2:
        raise ValueError(f"idx2 must be in [0, {max_idx2}], got {idx2}")
    if not 0 <= idx3 <= max_idx3:
        raise ValueError(f"idx3 must be in [0, {max_idx3}], got {idx3}")

    return idx2, idx3


def plot_first_two_dims_heatmap(
    X: np.ndarray,
    idx2: int,
    idx3: int,
    output_path: pathlib.Path,
    phi: int,
) -> None:
    heatmap = X[:, :, idx2, idx3]

    fig, axes = plt.subplots(1, 2, figsize=(10, 7))
    img = axes[0].imshow(np.log(heatmap+1e-6), origin="lower", aspect="auto", cmap="viridis")
    axes[0].set_title(f"Heatmap of distribution, phi={phi}, theta={idx2}, r={idx3}")
    axes[0].set_xlabel("mu")
    axes[0].set_ylabel("v_par")
    fig.colorbar(img, ax=axes[0], label="Value")

    img = axes[1].imshow(heatmap, origin="lower", aspect="auto", cmap="viridis")
    axes[1].set_title(f"Heatmap of distribution, phi={phi}, theta={idx2}, r={idx3}")
    axes[1].set_xlabel("mu")
    axes[1].set_ylabel("v_par")
    fig.colorbar(img, ax=axes[1], label="Value")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)


    plt.close(fig)


def main(phi: int, idx2: int | None, idx3: int | None, output: str | None, show: bool) -> None:
    config = load_config()
    data_dir = pathlib.Path(config["5d_phi_dir"])
    input_path = data_dir / f"dist_5d_phi{phi}.npy"

    if not input_path.exists():
        raise FileNotFoundError(f"Could not find tensor at {input_path}")

    X = np.load(input_path)
    idx2, idx3 = resolve_spatial_indices(X.shape, idx2, idx3)

    if output is None:
        output_path = pathlib.Path(__file__).parent / f"dist_5d_phi{phi}_theta{idx2}_r{idx3}.png"
    else:
        output_path = pathlib.Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_first_two_dims_heatmap(X, idx2, idx3, output_path, phi)
    print(f"Loaded tensor with shape {X.shape}")
    print(f"Saved plot to {output_path}")
    print(f"Plotted heatmap for X[:, :, {idx2}, {idx3}]")

    if show:
        img = plt.imread(output_path)
        plt.figure(figsize=(12, 8))
        plt.imshow(img)
        plt.axis("off")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot a heatmap of the first two dimensions X[:, :, idx2, idx3] from a saved dist_5d_phi tensor."
    )
    parser.add_argument("--phi", type=int, default=0, help="Phi index used in the file name.")
    parser.add_argument("--idx2", type=int, default=None, help="Fixed index for dimension 2. Defaults to the center.")
    parser.add_argument("--idx3", type=int, default=None, help="Fixed index for dimension 3. Defaults to the center.")
    parser.add_argument("--output", type=str, default=None, help="Path to the output figure.")
    parser.add_argument("--show", action="store_true", help="Display the saved figure after plotting.")

    args = parser.parse_args()
    main(args.phi, args.idx2, args.idx3, args.output, args.show)
