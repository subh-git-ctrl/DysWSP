# WSL environment

| Item | Observed |
| --- | --- |
| OS and kernel | Ubuntu 22.04.3 LTS, 6.18.58.1-microsoft-standard-WSL2 |
| CPU | Intel Core i7-13700H, 20 logical CPUs available to the process |
| Python | CPython 3.10.12 |
| RAM | 7.62 GiB total, 6.68 GiB available at diagnostic time |
| Swap | 2.00 GiB total and free at diagnostic time |
| Free disk | 634.67 GiB workspace, 932.73 GiB Linux temporary filesystem |
| PyTorch | 2.14.1+cpu, CUDA unavailable, CUDA build field unset |
| Graphics | No WSL /dev/dxg device visible. Probe ran on CPU. |
| Probe dependencies | Transformers 4.57.6, huggingface-hub 0.36.2, safetensors 0.8.0, tokenizers 0.22.2, NumPy 2.2.6 |
| Hugging Face cache | Default hub directory absent. One model repository cached in the probe directory after acquisition. |
| Connectivity | Hugging Face model API, PyPI Transformers index and PyTorch CPU index all returned HTTP 200 with network approval. In the sandbox all three failed DNS resolution (Errno -3). |

The system Python had NumPy 2.2.6 and uv 0.11.14. An existing local virtual environment supplied PyTorch 2.14.1+cpu through a site-packages path entry in a dedicated probe environment. Transformers and its dependencies were installed into that probe environment. No CUDA packages were installed.

Git started on `main` tracking `origin/main` for `25phoenix/DystopianBench-WSP`. The existing modified `.gitignore` was preserved.

## Reproduce in WSL

Run from the repository root. With the existing probe environment, skip the two package installation commands. For a fresh environment, the commands install the tested CPU stack. The temporary directory can be replaced with a persistent directory outside the repository if needed.

```bash
probe=/tmp/dystopianbench-local
export UV_CACHE_DIR="$probe/uv" HF_HOME="$probe/hf"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$probe"
uv venv "$probe/venv"
py="$probe/venv/bin/python"
uv pip install --python "$py" --index-url https://download.pytorch.org/whl/cpu 'torch==2.14.1+cpu'
uv pip install --python "$py" 'transformers==4.57.6' 'huggingface-hub==0.36.2' \
  'safetensors==0.8.0' 'tokenizers==0.22.2' 'numpy==2.2.6'
cache="$probe/hf/hub"
rev=12fd25f77366fa6b3b4b768ec3050bf629380bac
"$py" tools/local_probe/check_environment.py --cache "$cache"
HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 \
  "$py" tools/local_probe/benchmark_model.py "$cache" --revision "$rev" --download
export HF_HUB_OFFLINE=1
"$py" tools/local_probe/benchmark_model.py "$cache" --revision "$rev" --threads 4 > "$probe/benchmark-4.json"
"$py" tools/local_probe/benchmark_model.py "$cache" --revision "$rev" --threads 8 > "$probe/benchmark-8.json"
"$py" tools/local_probe/probe_activations.py "$cache" --revision "$rev" > "$probe/activations.json"
```

Acquisition requires network access. The offline commands use the pinned snapshot and require its cached files.
