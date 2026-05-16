# Neural Field Compression

## Install

Create a virtual environment and install the required packages:

```bash
pip install -r requirements.txt
```

Install the torch version compatible with your CUDA version (at least same major version). For example, for CUDA 12.8:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Install tinycudann (for HashGrid encoding):

```bash
pip install --no-build-isolation git+https://github.com/NVlabs/tiny-cuda-nn/#subdirectory=bindings/torch
```

On windows, to compile (with torch.compile), install triton-windows:
```bash
pip install -U "triton-windows<3.8"
```