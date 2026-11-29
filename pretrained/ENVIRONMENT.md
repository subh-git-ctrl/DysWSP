# Cloud environment verification

Verified on 28 November 2026 in `/workspace/DystopianBench-WSP` at Git commit `4ae4ab7`. Resource figures describe this cloud instance.

| Resource | Observed |
| --- | --- |
| Linux | Debian GNU/Linux 13.7 (trixie), kernel 6.18.57, x86-64 |
| CPU | 5 logical CPUs visible (`nproc` and affinity 0–4). The cgroup quota of 400,000 µs per 100,000 µs period provides 4 CPUs' worth of sustained capacity. |
| RAM | 32 GiB cgroup limit. `free -h` showed about 33 GiB total and 32 GiB available at inspection, with no active swap. |
| Disk | The shared overlay covering the repository and `/tmp` reported 63 GiB total and about 60 GiB available before installation. About 59 GiB remained afterward. The virtual environment occupied 1.5 GiB. |
| Python | CPython 3.12.14. The verification virtual environment used pip 25.0.1. |
| GPU | No GPU exposed to this instance was detected. There were no NVIDIA, DRM, or AMD KFD device nodes and no PCI display or accelerator-class devices. `nvidia-smi` was unavailable. The CPU build of PyTorch reported zero CUDA devices and had neither CUDA nor ROCm support compiled in. |

## Network access

The cloud runtime reported an enforced, restricted outbound allowlist using the `package_managers` preset, with no custom domains. Relevant allowed hosts include `pypi.org`, `files.pythonhosted.org`, `download.pytorch.org`, and `download-r2.pytorch.org`. HTTPS requests to the PyPI NumPy index and the PyTorch CPU index both returned HTTP 200, and package installation completed from those indexes.

`huggingface.co` is outside the configured allowlist. A direct HTTPS probe failed at the proxy with CONNECT 403. Transformers installed from PyPI and ran offline with randomly initialized weights. Hosted model or dataset downloads were not tested.

## Python package verification

All five packages installed from binary wheels in the repository's ignored `.venv/`. Pip reported no broken requirements.

| Package | Installed version | Functional check passed |
| --- | --- | --- |
| PyTorch (CPU-only) | `2.15.0+cpu` | Summed a CPU tensor and confirmed the build has no CUDA or ROCm support. |
| Hugging Face Transformers | `5.24.1` | Ran a tiny randomly initialized BERT model on the CPU with Hub offline mode enabled. Checked the shape and finiteness of its output. |
| NumPy | `2.5.5` | Checked a vector dot product against its expected result. |
| scikit-learn | `1.9.1` | Fit a linear regression and checked its prediction. |
| Matplotlib | `3.11.2` | Rendered a plot to an in-memory PNG with the headless Agg backend. |

The initial plot rendered with Fontconfig cache warnings. A repeat with writable directories for `XDG_CACHE_HOME` and `MPLCONFIGDIR` rendered without warnings. Disabling pip's cache removed its warning about the unwritable default cache directory.

## Reproduce the installation

Run from the repository root in a fresh virtual environment. These commands pin the versions verified above. Pip resolves transitive dependencies at install time.

```sh
python3 -m venv .venv
.venv/bin/python -m pip --isolated --disable-pip-version-check install \
  --no-cache-dir --only-binary=:all: \
  --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
.venv/bin/python -m pip --isolated --disable-pip-version-check install \
  --no-cache-dir --only-binary=:all: --index-url https://pypi.org/simple \
  'transformers==5.24.1' 'numpy==2.5.5' 'scikit-learn==1.9.1' 'matplotlib==3.11.2'
.venv/bin/python -m pip --disable-pip-version-check --no-cache-dir check
```
