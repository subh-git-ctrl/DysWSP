"""Report WSL resources, Python dependencies, cache presence and index connectivity."""
import argparse
import importlib.metadata
import os
import platform
import shutil
import urllib.error
import urllib.request
from pathlib import Path

ENDPOINTS = (
    "https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-135M-Instruct",
    "https://pypi.org/simple/transformers/",
    "https://download.pytorch.org/whl/cpu/torch/",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    print(platform.freedesktop_os_release()["PRETTY_NAME"], platform.release())
    print("Python", platform.python_version(), "logical CPUs", len(os.sched_getaffinity(0)))
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            print(line)
            break
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.split(":")[0] in {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}:
            print(line)
    for label, path in (("workspace", "."), ("temporary filesystem", "/tmp")):
        print(label, "free GiB", round(shutil.disk_usage(path).free / 2**30, 2))
    for package in ("torch", "transformers", "huggingface-hub", "safetensors", "tokenizers", "numpy"):
        try:
            print(package, importlib.metadata.version(package))
        except importlib.metadata.PackageNotFoundError:
            print(package, "absent")
    try:
        import torch
        print("CUDA available", torch.cuda.is_available(), "CUDA build", torch.version.cuda)
    except (ImportError, OSError) as exc:
        print("PyTorch import failed:", exc)
    xdg_cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    hf_home = Path(os.environ.get("HF_HOME", xdg_cache / "huggingface"))
    default_cache = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
    for label, cache in (("default HF cache", default_cache), ("probe cache", args.cache)):
        if cache is not None:
            print(label, "exists", cache.is_dir(), "model repos", len(list(cache.glob("models--*"))))
    if not args.offline:
        for url in ENDPOINTS:
            try:
                with urllib.request.urlopen(url, timeout=10) as response:
                    print(url, response.status)
            except (urllib.error.URLError, TimeoutError) as exc:
                print(url, type(exc).__name__, exc)


if __name__ == "__main__":
    main()
