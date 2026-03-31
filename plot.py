import matplotlib.pyplot as plt
import json


dirs = [
    "/home/mind/hvernina/nf-compression/outputs/2026-03-31_14-57-07/Phi_3D_d00400",
    "/home/mind/hvernina/nf-compression/outputs/2026-03-31_15-21-59/Phi_3D_d00400"
]
labels = ["none", "cossim"]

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
