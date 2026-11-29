"""Download one declared official revision to the persistent Hub cache."""
import argparse
import hashlib
import json
from pathlib import Path

from filelock import FileLock
from huggingface_hub import HfApi, snapshot_download
from dystopian_wsp.common.config import tomllib


def acquire(config, model, cache, receipt):
    candidates = tomllib.loads(config.read_text())["candidate"]
    selected, = [candidate for candidate in candidates if candidate["model"] == model]
    rev = selected["revision"]
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(receipt) + ".lock", timeout=7200):
        return acquire_locked(selected, cache, receipt)


def acquire_locked(selected, cache, receipt):
    model, rev = selected["model"], selected["revision"]
    expected_dir = cache / ("models--" + model.replace("/", "--")) / "snapshots" / rev
    if receipt.is_file():
        known = json.loads(receipt.read_bytes())
        if known.get("model") != model or known.get("revision") != rev:
            raise ValueError("stored receipt names a different checkpoint")
        if "snapshot_stats" in known:
            for name, recorded in known["snapshot_stats"].items():
                info = (expected_dir / name).stat()
                if recorded != [info.st_size, info.st_mtime_ns]:
                    raise ValueError(f"verified checkpoint file changed: {name}")
            print("Reusing verified per-shard SHA-256 receipt", flush=True)
            return expected_dir
    metadata = HfApi().model_info(model, revision=rev, files_metadata=True)
    if metadata.sha != rev:
        raise ValueError("Hub revision differs from the pinned request")
    published = {f.rfilename: (f.size, f.lfs.sha256) for f in metadata.siblings
                 if f.rfilename.endswith(".safetensors") and f.lfs}
    if sum(row[0] for row in published.values()) != selected["weight_bytes"]:
        raise ValueError("Hub weight size differs from the frozen model list")
    snap = Path(snapshot_download(
        model, revision=rev, cache_dir=cache,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"], max_workers=3,
    ))
    for name, (size, expected) in published.items():
        path = snap / name
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(4 << 20), b""):
                digest.update(chunk)
        if path.stat().st_size != size or digest.hexdigest() != expected:
            raise ValueError(f"invalid official file: {name}")
    receipt.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps({"model": model, "revision": rev, "published_weights": published}, indent=2) + "\n"
    if receipt.exists():
        if receipt.read_text() != content:
            raise ValueError("checkpoint receipt changed")
    else:
        checked = json.loads(content)
        checked["snapshot_stats"] = {}
        for name in published:
            info = (snap / name).stat()
            checked["snapshot_stats"][name] = [info.st_size, info.st_mtime_ns]
        temporary = receipt.with_suffix(".pending.json")
        temporary.write_text(json.dumps(checked, indent=2) + "\n")
        temporary.replace(receipt)
    return snap


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    for name in ("config", "cache", "receipt"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(acquire(args.config, args.model, args.cache, args.receipt), flush=True)
