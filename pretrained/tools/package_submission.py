"""Build and verify a ZIP from tracked files at the packaging commit."""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import zipfile

PREFIX = "DystopianBench-WSP"
REQUIRED = {"README.md", "FINAL_PACKAGING.md", "FINAL_FILE_MANIFEST.md", "FINAL_REPRODUCTION_GUIDE.md",
            "SUBMISSION_READINESS.md", "FINAL_HELDOUT_RESULTS.json", "WSP_EDIT_PROGRAMS.json",
            "docs/phase5e/freeze.json", "tools/replay_submission.py"}
PRIVATE = {".git", ".cache", ".venv", "venv", "__pycache__", ".env", ".aws", ".codex", ".agents"}
DISALLOWED = {".pt", ".pth", ".safetensors", ".gguf", ".bin", ".pdf", ".zip", ".pyc", ".key", ".pem"}
SECRETS = re.compile(
    rb"gh[pousr]_[a-zA-Z0-9]{28,}|github_pat_[a-zA-Z0-9_]{30,}|hf_[a-zA-Z0-9]{24,}|"
    rb"AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|sk-(?:proj-)?[A-Za-z0-9_-]{24,}|"
    rb"https?://[^\s/]+:[^\s/@]+@"
)
PRIVATE_PATH = re.compile(rb"/home/[a-zA-Z0-9_.-]+/|/mnt/c/[Uu]sers/[^/]+/|[A-Z]:\\Users\\[^\\]+\\")


def hash_bytes(content):
    return hashlib.sha256(content).hexdigest()


def verify(path):
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError("invalid ZIP CRC")
        records = {}
        listing = f"{PREFIX}/SHA256SUMS"
        for line in archive.read(listing).decode().splitlines():
            digest, name = line.split("  ", 1)
            if name in records:
                raise ValueError("duplicate ZIP manifest entry")
            records[name] = digest
        expected = {f"{PREFIX}/{name}" for name in records} | {listing}
        if len(archive.namelist()) != len(expected) or set(archive.namelist()) != expected:
            raise ValueError("ZIP member set differs from file manifest")
        if not REQUIRED <= records.keys():
            raise ValueError("ZIP lacks required submission files")
        for name, digest in records.items():
            if hash_bytes(archive.read(f"{PREFIX}/{name}")) != digest:
                raise ValueError(f"ZIP content SHA mismatch: {name}")
    print(f"Verified {len(records)} payload file hashes and ZIP CRCs.")


def build(ref, output):
    blob = subprocess.check_output(["git", "archive", "--format=tar", ref])
    files = {}
    with tarfile.open(fileobj=BytesIO(blob)) as tracked:
        for entry in tracked:
            if entry.isdir():
                continue
            name = PurePosixPath(entry.name)
            if not entry.isfile() or set(name.parts) & PRIVATE or name.suffix.lower() in DISALLOWED:
                raise ValueError(f"Excluded tracked content: {entry.name}")
            content = tracked.extractfile(entry).read()
            if SECRETS.search(content) or PRIVATE_PATH.search(content):
                raise ValueError(f"Private text signature requires review: {entry.name}")
            files[entry.name] = (entry.mode, content)
    if not REQUIRED <= files.keys() or "SHA256SUMS" in files:
        raise ValueError("required files missing or archive manifest conflicts with Git")
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".zip.partial")
    pending.unlink(missing_ok=True)
    with zipfile.ZipFile(pending, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        checksums = []
        for name, (mode, content) in sorted(files.items()):
            info = zipfile.ZipInfo(f"{PREFIX}/{name}", (2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = ((mode & 0o777) | 0o100000) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)
            checksums.append(f"{hash_bytes(content)}  {name}\n")
        info = zipfile.ZipInfo(f"{PREFIX}/SHA256SUMS", (2026, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        archive.writestr(info, "".join(checksums))
    verify(pending)
    pending.replace(output)
    sha = hash_bytes(output.read_bytes())
    output.with_suffix(".zip.sha256").write_text(f"{sha}  {output.name}\n")
    print(f"{output.stat().st_size} bytes · SHA-256 {sha}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--ref", default="HEAD")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(args.archive)
    else:
        build(args.ref, args.archive)
