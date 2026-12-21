"""Checkpoint selection, manifest verification and bounded TAR reads for Studio."""

from __future__ import annotations

import base64
import os
import stat
import tarfile
from dataclasses import dataclass
from pathlib import Path

import yaml

from .common import Object, identifier, read_bytes, read_json, safe_relative, serialize, sha256

_CHUNK = 2 * 1024 * 1024
_BLOCK = tarfile.BLOCKSIZE


def _regular_tree(path: Path, depth: int = 0) -> None:
    if depth > 16 or path.is_symlink():
        raise ValueError("Invalid or linked artifact")
    if path.is_dir():
        for child in path.iterdir():
            _regular_tree(child, depth + 1)
    elif not path.is_file():
        raise ValueError("Invalid artifact type")


def export_arguments(output: Path, q: Object) -> list[str]:
    """Only submit an explicitly selected run with passing production checks."""
    key = identifier(q, "checkpoint")
    config = output.parent / "model.yml"
    model = (yaml.safe_load(read_bytes(config)) or {}) if config.is_file() else {}
    vision = model.get("architecture") == "vision_multitask"
    expected = "onnx" if vision else "safetensors"
    if q.get("format", expected) != expected:
        raise ValueError(f"This recipe requires {expected} export")
    if q.get("parity", vision) is not vision:
        raise ValueError("ONNX requires prepared parity. For text and VLM use Test offline.")
    if vision:
        parity = output / "studio-parity"
        if parity.is_symlink() or (parity / key).is_symlink() or (parity / key).exists():
            raise ValueError("Unsafe or existing parity location")
    folder = output / "checkpoints" / key
    # MaatML resolves existing paths before looking up run IDs.
    if (
        key.startswith("-")
        or (output.parent / key).exists()
        or folder.parent.is_symlink()
        or not folder.is_dir()
        or (output / "eval").is_symlink()
        or (output / "export").is_symlink()
    ):
        raise ValueError("Invalid checkpoint")
    _regular_tree(folder)
    destination = output / "export" / key
    if destination.is_symlink() or (
        destination.exists() and (not destination.is_dir() or any(destination.iterdir()))
    ):
        raise ValueError("An export already exists for this checkpoint. Verify it in Models.")
    report = read_json(output / "eval" / f"{key}.json")
    gates = report.get("gates") or {}
    checks = gates.get("results") or {}
    blocking = [item for item in checks.values() if item.get("tier") == "blocking"]
    if (
        report.get("passed") is not True
        or gates.get("passed") is not True
        or gates.get("smoke") is not False
        or not blocking
        or any(item.get("passed") is not True for item in blocking)
    ):
        raise ValueError("A passing production evaluation is required before export")
    args = ["export", ".", "--checkpoint", key]
    if "format" in q or vision:
        args.extend(["--format", expected])
    if vision:
        args.append("--parity-prepared")
    return args


@dataclass(frozen=True)
class _Member:
    path: Path
    header: bytes
    size: int
    start: int


@dataclass(frozen=True)
class _Archive:
    root: Path
    members: list[_Member]
    version: str
    total: int
    evidence: Object


def _archive(output: Path, key: str) -> _Archive:
    root = output / "export" / key
    if root.parent.is_symlink() or root.is_symlink() or not root.is_dir():
        raise ValueError("Invalid export directory")
    manifest = read_json(root / "manifest.json")
    evidence = manifest.get("gate_evidence") or {}
    if (
        manifest.get("run_id") != key
        or evidence.get("run_id") != key
        or evidence.get("gated") is not True
        or evidence.get("passed") is not True
        or evidence.get("smoke_gated") is not False
    ):
        raise ValueError("Missing or invalid production gate evidence")
    entries = manifest.get("files")
    if not isinstance(entries, list) or not entries or len(entries) > 4096:
        raise ValueError("Invalid export file list")
    names = {"manifest.json"}
    for entry in entries:
        name = entry.get("path") if isinstance(entry, dict) else None
        if (
            not isinstance(name, str)
            or not safe_relative(Path(name))
            or name != Path(name).as_posix()
            or name in names
            or "\\" in name
            or ":" in name
            or "\x00" in name
            or len(Path(name).parts) > 16
        ):
            raise ValueError("Invalid export file path")
        names.add(name)
    architecture = manifest.get("architecture")
    if architecture == "vision_multitask":
        if not {"model.onnx", "config.json"} <= names:
            raise ValueError("Missing ONNX deployment assets")
        parity = output / "studio-parity"
        if parity.is_symlink() or (parity / key).is_symlink():
            raise ValueError("Invalid parity location")
        from .staging import digest

        report = read_json(parity / key / f"{key}.json")
        prepared = output / "prepared"
        if prepared.is_symlink():
            raise ValueError("Invalid parity population")
        gates = report.get("gates") or {}
        checks = [v for v in gates.get("results", {}).values() if v.get("tier") == "blocking"]
        if (
            report.get("passed") is not True
            or gates.get("passed") is not True
            or gates.get("smoke") is not False
            or not checks
            or any(item.get("passed") is not True for item in checks)
            or gates.get("benchmark_sha256") != digest(prepared / "test.jsonl")
        ):
            raise ValueError("Missing or failed ONNX production parity")
        evidence = {**evidence, "parity": gates}
    if architecture == "vlm_sft":
        required = {"config.json", "tokenizer_config.json"}
        if (
            not required <= names
            or not names.intersection({"preprocessor_config.json", "processor_config.json"})
            or not names.intersection({"tokenizer.json", "tokenizer.model", "vocab.json"})
            or not names.intersection({"model.safetensors", "model.safetensors.index.json"})
        ):
            raise ValueError("Missing VLM weights, tokenizer or processor assets")
    members = []
    identity = []
    cursor = 0
    for name in sorted(names):
        path = root
        for part in Path(name).parts:
            path /= part
            if path.is_symlink():
                raise ValueError("Artifact links are not allowed")
        info = path.stat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Expected regular export file")
        identity.append((name, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
        meta = tarfile.TarInfo(name)
        meta.size = info.st_size
        header = meta.tobuf(format=tarfile.PAX_FORMAT)
        members.append(_Member(path, header, meta.size, cursor))
        cursor += len(header) + meta.size + (-meta.size % _BLOCK)
    return _Archive(root, members, sha256(serialize(identity)), cursor + 2 * _BLOCK, evidence)


def verify_export(output: Path, q: Object) -> Object:
    """Check all manifest paths before invoking the standard MaatML verifier."""
    from ..export.manifest import verify_manifest

    key = identifier(q, "checkpoint")
    archive = _archive(output, key)
    _regular_tree(archive.root)
    errors = verify_manifest(archive.root)
    if errors:
        raise ValueError(f"Export verification failed: {errors[0][:240]}")
    if archive.version != _archive(output, key).version:
        raise ValueError("Export changed during verification")
    return {
        "verified": True,
        "files": len(archive.members) - 1,
        "bytes": sum(m.size for m in archive.members if m.path != archive.root / "manifest.json"),
        "total": archive.total,
        "version": archive.version,
        "gateEvidence": archive.evidence,
    }


def bundle_chunk(output: Path, q: Object) -> Object:
    """Serve a deterministic TAR range. No temporary copy or whole-file buffer."""
    key = identifier(q, "checkpoint")
    archive = _archive(output, key)
    if archive.version != q.get("version"):
        raise ValueError("Export changed. Verify again before downloading.")
    offset = q.get("offset")
    if type(offset) is not int or not 0 <= offset < archive.total:
        raise ValueError("Invalid bundle offset")
    if not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("Bundle download requires no-follow file opens")
    end = min(offset + _CHUNK, archive.total)
    # Zero initialization supplies the padding after each file and the TAR terminator.
    data = bytearray(end - offset)
    for member in archive.members:
        payload = member.start + len(member.header)
        start = max(member.start, offset)
        stop = min(payload, end)
        if start < stop:
            data[start - offset : stop - offset] = member.header[
                start - member.start : stop - member.start
            ]
        start = max(payload, offset)
        stop = min(payload + member.size, end)
        if start < stop:
            with os.fdopen(os.open(member.path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
                stream.seek(start - payload)
                n = stream.readinto(memoryview(data)[start - offset : stop - offset])
                if n != stop - start:
                    raise ValueError("Incomplete export file")
    if _archive(output, key).version != archive.version:
        raise ValueError("Export changed during download")
    return {
        "base64": base64.b64encode(data).decode("ascii"),
        "eof": end == archive.total,
        "total": archive.total,
    }
