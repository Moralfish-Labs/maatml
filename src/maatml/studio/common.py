"""Bounded file operations and the synchronous job port used by Studio."""

from __future__ import annotations

import json
import os
import re
import stat
import sys
import tempfile
import uuid
from dataclasses import dataclass
from hashlib import sha256 as _sha256
from pathlib import Path
from typing import Any

MAX_DATA = 7 * 1024 * 1024
Object = dict[str, Any]


def new_id() -> str:
    return str(uuid.uuid4())


def sha256(data: bytes) -> str:
    return _sha256(data).hexdigest()


def string(q: Object, key: str) -> str:
    value = q.get(key)
    if not isinstance(value, str) or not value.strip() or len(value.encode()) > 160:
        raise ValueError(f"Missing or invalid {key}")
    return value


def identifier(q: Object, key: str) -> str:
    value = string(q, key)
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", value):
        raise ValueError("Invalid identifier")
    return value


def safe_relative(path: Path) -> bool:
    return bool(path.parts) and not path.anchor and ".." not in path.parts


def read_bytes(path: Path, limit: int = MAX_DATA) -> bytes:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("Expected a regular file")
    with path.open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("File exceeds the studio size limit")
    return data


def read_json(path: Path) -> Any:
    return json.loads(read_bytes(path))


def serialize(data: Any) -> bytes:
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def put(path: Path, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def write_json(path: Path, data: Any) -> None:
    put(path, serialize(data))


def records(root: Path) -> list[Object]:
    paths = (p / "meta.json" for p in root.iterdir() if not p.is_symlink()) if root.exists() else ()
    return sorted(
        (read_json(p) for p in paths if p.is_file()), key=lambda row: row["created"], reverse=True
    )


def receive() -> Object:
    line = sys.stdin.buffer.readline(16 * 1024 * 1024)
    if not line.endswith(b"\n"):
        raise ValueError("Missing or oversized host message")
    data = json.loads(line)
    if not isinstance(data, dict):
        raise ValueError("Expected a host message")
    return data


def send(message: Object) -> None:
    sys.stdout.buffer.write(serialize(message) + b"\n")
    sys.stdout.buffer.flush()


def _exchange(op: str, **fields: Any) -> Object | None:
    send({"op": op, **fields})
    reply = receive()
    if "error" in reply:
        raise ValueError(reply["error"])
    result = reply["result"]
    if result is not None and not isinstance(result, dict):
        raise ValueError("Invalid host job")
    return result


class Host:
    """Only the host can execute a job."""

    def submit(self, **fields: Any) -> Object:
        result = _exchange("submit", **fields)
        if result is None:
            raise ValueError("Missing job")
        return result

    def get(self, key: str) -> Object | None:
        return _exchange("get", id=key)

    def cancel(self, key: str) -> None:
        _exchange("cancel", id=key)


@dataclass
class Studio:
    root: Path
    config: Object
    transfer: bool
    jobs: Host


def _rows(rows: Any) -> list[Object]:
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Each sample must be an object")
    return rows


def dataset(data: bytes) -> list[Object]:
    return _rows([json.loads(line) for line in data.decode().split("\n") if line.strip()])


def encode(rows: Any) -> bytes:
    data = b"".join(serialize(row) + b"\n" for row in _rows(rows))
    if len(data) > MAX_DATA:
        raise ValueError("Dataset exceeds 7 MiB")
    return data
