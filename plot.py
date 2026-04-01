import matplotlib.pyplot as plt
import json


dirs = [
    "C:/Users/Hippolyte/Documents/INRIA/nf-compression/outputs/2026-04-01_17-34-43/Phi_3D_d00402",
    "C:/Users/Hippolyte/Documents/INRIA/nf-compression/outputs/2026-04-01_17-37-48/Phi_3D_d00402"
]
labels = ["none", "clipping"]

plt.figure()
for k in range(len(dirs)):
    dir = dirs[k]
    with open(f"{dir}/nf/eval_metrics.json", "r") as f:
        eval_metrics = json.load(f)
    plt.plot(eval_metrics["mse"], label=labels[k])
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.yscale("log")
plt.legend()
plt.tight_layout()
plt.savefig("mse_comparison.svg")

plt.figure()
for k in range(len(dirs)):
    dir = dirs[k]
    with open(f"{dir}/nf/train_metrics.json", "r") as f:
        metrics = json.load(f)
    plt.plot(metrics["loss"], label=labels[k])
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.yscale("log")
plt.legend()
plt.tight_layout()
plt.savefig("loss_comparison.svg")
