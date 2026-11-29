"""Immutable, content-checked artifacts scoped to an experiment directory."""
import hashlib
import io
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import BaseModel
import torch

from .contracts import Lookup, TensorRef


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ArtifactStore:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        Lookup(path=name, sha256="0" * 64)
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root) or path == self.root:
            raise ValueError("artifact escapes run directory")
        return path

    def write(self, name: str, data: bytes) -> Lookup:
        path = self.path(name)
        ref = Lookup(path=name, sha256=hashlib.sha256(data).hexdigest())
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            temporary.write_bytes(data)
            try:
                path.hardlink_to(temporary)
            except FileExistsError:
                self.verify(ref)
        finally:
            temporary.unlink()
        return ref

    def json(self, name: str, record: BaseModel) -> Lookup:
        return self.write(name, (record.model_dump_json(indent=2) + "\n").encode())

    def tensor(self, name: str, key: str, value: torch.Tensor) -> TensorRef:
        stream = io.BytesIO()
        value = value.detach().cpu().contiguous().clone()
        torch.save({key: value}, stream)
        return TensorRef(
            artifact=self.write(name, stream.getvalue()), key=key,
            shape=list(value.shape), dtype=str(value.dtype),
        )

    def verify(self, ref: Lookup) -> Path:
        path = self.path(ref.path)
        if digest_file(path) != ref.sha256:
            raise ValueError(f"artifact hash mismatch: {ref.path}")
        return path
