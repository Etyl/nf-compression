import torch
from torch import Tensor
import matplotlib.pyplot as plt
import pathlib


@torch.no_grad()
def get_moment(X: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Compute density, mean parallel velocity, and temperature from a 5D distribution.

    X: (N_vpar, N_mu, N_x, N_y)
    Returns: density, velocity, temperature — each (N_x, N_y)
    """
    density = X.sum(dim=(0, 1))
    v_par = torch.linspace(-4, 4, X.shape[0], device=X.device)

    velocity = (X * v_par[:, None, None, None]).sum(dim=(0, 1)) / density

    diff2 = (velocity - v_par[:, None, None, None]) ** 2
    temperature = (X * diff2).sum(dim=(0, 1)) / density

    return density, velocity, temperature


def plot_moment(X: Tensor, X_rec: Tensor, output_dir: pathlib.Path, name: str):
    assert X.dim() == 2
    fig, axes = plt.subplots(1, 2)
    axes[0].imshow(X.detach().cpu().numpy())
    axes[1].imshow(X_rec.detach().cpu().numpy())
    axes[0].set_title("Original")
    axes[1].set_title("Reconstructed")
    axes[0].axis("off")
    axes[1].axis("off")
    plt.colorbar(axes[0].images[0], ax=axes[0])
    plt.colorbar(axes[1].images[0], ax=axes[1])
    plt.tight_layout()
    low_name = name.lower().replace(" ", "_")
    fig.savefig(output_dir / f"{low_name}.png")
    plt.close(fig)


def eval_moments(X: Tensor, X_rec: Tensor, output_dir: pathlib.Path) -> dict:
    assert X.shape == X_rec.shape, f"Shape mismatch: {X.shape} vs {X_rec.shape}"

    print("X_rec mse:", torch.mean((X - X_rec) ** 2).item())

    density, velocity, temperature = get_moment(X)
    density_rec, velocity_rec, temperature_rec = get_moment(X_rec)

    plot_moment(density, density_rec, output_dir, "Density")
    plot_moment(velocity, velocity_rec, output_dir, "Velocity")
    plot_moment(temperature, temperature_rec, output_dir, "Temperature")

    mse_density = torch.mean((density - density_rec) ** 2).item()
    mse_velocity = torch.mean((velocity - velocity_rec) ** 2).item()
    mse_temperature = torch.mean((temperature - temperature_rec) ** 2).item()

    psnr_density = 10 * torch.log10(density.max() ** 2 / mse_density).item()
    psnr_velocity = 10 * torch.log10(velocity.max() ** 2 / mse_velocity).item()
    psnr_temperature = 10 * torch.log10(temperature.max() ** 2 / mse_temperature).item()

    return dict(
        mse_density=mse_density,
        mse_velocity=mse_velocity,
        mse_temperature=mse_temperature,
        psnr_density=psnr_density,
        psnr_velocity=psnr_velocity,
        psnr_temperature=psnr_temperature,
    )
