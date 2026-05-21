import torch
import yaml
import argparse
import pathlib
from datetime import datetime
import os
import numpy as np

from nf import NFCompressor
from wavelet import WaveletCompressor
from jpeg2k import Jpeg2kCompressor
from modules.utils import save_metrics
from moments import eval_moments

PHI = 0


def main(output: str | None, device: str):
    config_files = pathlib.Path(__file__).parent / "config_files.yml"
    config_dir = pathlib.Path(__file__).parent / "configs"

    if output is None:
        output = pathlib.Path(".") / "outputs" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    else:
        output = pathlib.Path(output)
    os.makedirs(output, exist_ok=True)
    config_files = yaml.safe_load(open(config_files))

    print("Loading tensor...")
    data_dir = pathlib.Path(config_files["5d_phi_dir"])
    X = np.load(data_dir / f"dist_5d_phi{PHI}.npy")
    X = torch.from_numpy(X).to(device, torch.float32)
    scale = X.abs().max().item()
    X = X / scale

    config = yaml.safe_load(open(config_dir / "nf_5d.yml"))
    config["scale"] = scale
    compressor_nf = NFCompressor(config, X.shape)

    config = yaml.safe_load(open(config_dir / "wavelet.yml"))
    config["scale"] = scale
    compressor_wavelet = WaveletCompressor(config)

    config = yaml.safe_load(open(config_dir / "jpeg2k.yml"))
    config["scale"] = scale
    compressor_jpeg2k = Jpeg2kCompressor(config)

    curr_output = output / f"phi{PHI:03d}"
    os.makedirs(curr_output, exist_ok=True)

    # wavelet_metrics_train, wavelet_metrics_eval = compressor_wavelet.compress(X, curr_output / "wavelet")
    # X_rec = compressor_wavelet.reconstruct(X.shape).to(X)
    # moment_metrics = eval_moments(X, X_rec, curr_output / "wavelet")
    # wavelet_metrics = {**wavelet_metrics_eval, **moment_metrics}
    # save_metrics(wavelet_metrics, wavelet_metrics_eval, curr_output / "wavelet")
    # print(f"Wavelet compression: {wavelet_metrics_eval['mse']:.6f} MSE, {wavelet_metrics_eval['psnr']:.2f} PSNR")

    jpeg2k_metrics_train, jpeg2k_metrics_eval = compressor_jpeg2k.compress(X, curr_output / "jpeg2k")
    X_rec = compressor_jpeg2k.reconstruct(X.shape).to(X)
    moment_metrics = eval_moments(X, X_rec, curr_output / "jpeg2k")
    jpeg2k_metrics = {**jpeg2k_metrics_eval, **moment_metrics}
    save_metrics(jpeg2k_metrics, jpeg2k_metrics_eval, curr_output / "jpeg2k")
    print(f"JPEG2000 compression: {jpeg2k_metrics_eval['mse']:.6f} MSE, {jpeg2k_metrics_eval['psnr']:.2f} PSNR, ratio {jpeg2k_metrics_eval['compression_ratio']:.2f}")

    # nf_metrics_train, nf_metrics_eval = compressor_nf.compress(X, curr_output / "nf")
    # X_rec = compressor_nf.reconstruct(X.shape).to(X)
    # moment_metrics = eval_moments(X, X_rec, curr_output / "nf")
    # nf_metrics = {**nf_metrics_eval, **moment_metrics}
    # save_metrics(nf_metrics_train, nf_metrics, curr_output / "nf")
    # print(f"NF compression: {nf_metrics_eval['mse'][-1]:.6f} MSE, {nf_metrics_eval['psnr'][-1]:.2f} PSNR")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compress a tensor using a neural network.")
    parser.add_argument("--output", type=str, default=None, help="Path to save the compressed model.")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use.")

    args = parser.parse_args()
    main(args.output, args.device)
