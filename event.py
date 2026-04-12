import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import Tensor
import yaml
import matplotlib.pyplot as plt
import argparse
import pathlib
import h5py
from datetime import datetime
import os
import json
import mne

from nf import NFCompressor
from wavelet import WaveletCompressor



def save_metrics(train_metrics: dict, eval_metrics: dict, output_dir: pathlib.Path):
    with open(output_dir / "eval_metrics.json", "w") as f:
        json.dump(eval_metrics, f, indent=4)
    with open(output_dir / "train_metrics.json", "w") as f:
        json.dump(train_metrics, f, indent=4)

    if "loss" in train_metrics:
        plt.figure()
        plt.plot(train_metrics["time"], train_metrics["loss"])
        plt.xlabel("Time (s)")
        plt.ylabel("Loss")
        plt.title("Training Loss over time")
        plt.yscale("log")
        plt.tight_layout()
        plt.savefig(output_dir / "training_loss.svg")
        plt.close()

    if "grad_norm" in train_metrics:
        plt.figure()
        plt.plot(train_metrics["grad_norm"])
        plt.xlabel("Step")
        plt.ylabel("Gradient Norm")
        plt.yscale("log")
        plt.tight_layout()
        plt.savefig(output_dir / "training_grad_norm.svg")
        plt.close()

    if isinstance(eval_metrics["mse"], list) and len(eval_metrics["mse"]) > 1:
        plt.figure()
        plt.figure()
        plt.plot(eval_metrics["mse"])
        plt.xlabel("Epoch")
        plt.ylabel("MSE")
        plt.title("Training MSE over epochs")
        plt.yscale("log")
        plt.tight_layout()
        plt.savefig(output_dir / "training_mse.png")
        plt.close()


def main(output: str | None, device: str):
    config_files = pathlib.Path(__file__).parent / "config_files.yml"
    config_dir = pathlib.Path(__file__).parent / "configs"

    if output is None:
        output = pathlib.Path(".") / "outputs" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    else:
        output = pathlib.Path(output)
    os.makedirs(output, exist_ok=True)
    config_files = yaml.safe_load(open(config_files))


    file_path = "data/chb01_03.edf"

    raw = mne.io.read_raw_edf(file_path, preload=True)
    raw.pick_types(eeg=True)

    X = raw.get_data().T
    max_x = np.abs(X).max()
    X = X / max_x
    X = torch.from_numpy(X[750_000:800_000]).to(device, torch.float32)

    config = yaml.safe_load(open(config_dir / "nf_ts.yml"))
    compressor_nf = NFCompressor(config, X.shape)

    curr_output = output / pathlib.Path(file_path).stem
    os.makedirs(curr_output, exist_ok=True)

    nf_metrics, nf_metrics_eval = compressor_nf.compress(X, curr_output / "nf")
    save_metrics(nf_metrics, nf_metrics_eval, curr_output / "nf")
    print(f"NF compression: {nf_metrics_eval['mse'][-1]:.6f} MSE, {nf_metrics_eval['psnr'][-1]:.2f} PSNR")

    model = compressor_nf.model
    input_X = torch.arange(X.shape[0], device=X.device).float() / X.shape[0] * 2 - 1
    with torch.no_grad():
        pred_X, embed_X = model(input_X.unsqueeze(-1), return_features=True)
        pred_X = pred_X.squeeze().cpu().numpy()
        embed_X = embed_X.squeeze().cpu().numpy()

    np.save(curr_output / "embeddings.npy", embed_X)

    return
    for k in range(X.shape[1]):
        plt.figure()
        plt.plot(X.cpu().numpy()[:, k], label="Original")
        plt.plot(pred_X[:, k], label="NF Prediction")
        plt.xlabel("Time")
        plt.ylabel("Value")
        plt.legend()
        plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compress a tensor using a neural network.")
    parser.add_argument("--output", type=str, default=None, help="Path to save the compressed model.")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use.")

    args = parser.parse_args()
    main(args.output, args.device)
