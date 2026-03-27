import matplotlib.pyplot as plt
import yaml
import json
import pathlib
from collections import defaultdict


def main(output_path: str, key: str):

    key_parse = key.split("/")

    output = pathlib.Path(output_path)
    with open(output / "results.json", "r") as f:
        result = json.load(f)

    # Group results by matching config key
    grouped_results = defaultdict(list)

    for r in result:
        config = yaml.safe_load(open(output / f"nf_config_{r['config_id']}" / "config.yaml"))
        value = None
        try:
            for k in key_parse:
                config = config[k]
            value = config
        except KeyError:
            print(f"Key {key} not found in config {r['config_id']}")
            continue

        grouped_results[value].append(r)

    # Plot Pareto frontier
    plt.figure()
    for value, results in grouped_results.items():
        model_sizes = [r["model_size"] for r in results]
        psnr_values = [r["psnr"] for r in results]
        plt.scatter(model_sizes, psnr_values, label=f"{key}={value}")
    plt.xlabel("Model Size (KB)")
    plt.ylabel("PSNR (dB)")
    plt.title("Pareto Frontier")
    plt.legend()
    plt.loglog()

    plt.tight_layout()
    plt.savefig(output / f"{key.replace('/', '-')}_pareto_frontier.svg")
    plt.close()



if __name__ == "__main__":
    output_path = "C:/Users/Hippolyte/Documents/INRIA/nf-compression/outputs/2026-03-27_14-51-21"
    key = "positional_encoding/size"
    main(output_path, key)