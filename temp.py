import torch
from torch import Tensor
import yaml
import matplotlib.pyplot as plt
import pathlib
import h5py
from math import log10
import numpy as np
from PIL import Image

from nf import NFCompressor


DEVICE = "cuda"
output_path = pathlib.Path("outputs") / "2026-04-15_19-03-58" / "image" / "nf"


file_path = pathlib.Path(__file__).parent / "data" / "image.png"
image = Image.open(file_path)
X = np.array(image)[:,:,:3]
X = torch.from_numpy(X).to(DEVICE, torch.float32)
min_val = X.min().item()
X = X - min_val
scale = X.abs().max().item()
X = X / scale


config = yaml.safe_load(open(output_path / "config.yaml"))
compressor = NFCompressor(config, X.shape)
compressor.model.eval()
compressor.model.to(DEVICE)
compressor.model.load_state_dict(torch.load(output_path / "model.pt"))




X_hat = compressor.reconstruct(X.shape)
mse = torch.mean((X - X_hat) ** 2).item()
psnr = 10 * log10(1 / mse) if mse > 0 else float("inf")
print(f"MSE: {mse:.6f}, PSNR: {psnr:.2f} dB")


plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.imshow(X.cpu().numpy(), cmap="viridis")
plt.title("Original Tensor")
plt.axis("off")
plt.subplot(1, 2, 2)
plt.imshow(X_hat.cpu().numpy(), cmap="viridis")
plt.title("Reconstructed Tensor")
plt.tight_layout()
plt.axis("off")
plt.show()