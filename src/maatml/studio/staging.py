"""Freeze declared model inputs and bind transfer consent to missing content."""

from __future__ import annotations

import re
import shutil
import stat
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ..utils.io import sha256_file
from . import media
from .common import (
    Object,
    Studio,
    dataset,
    identifier,
    read_bytes,
    safe_relative,
    serialize,
    sha256,
    string,
)


def digest(path: Path) -> str:
    """Hash regular files only, never symbolic links or device nodes."""
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("Expected a regular file")
    return sha256_file(path)


def _cached(blob: Path, expected: str) -> bool:
    try:
        return digest(blob) == expected
    except FileNotFoundError:
        return False


def _template_file(recipe: Object, name: Path) -> Path:
    root = Path(recipe["path"])
    if not root.is_absolute() or not safe_relative(name) or name.parts[0] == "output":
        raise ValueError("Invalid recipe input path")
    path = root / name
    if not path.resolve(strict=True).is_relative_to(root.resolve(strict=True)) or not stat.S_ISREG(
        path.lstat().st_mode
    ):
        raise ValueError("Recipe input outside project or not a regular file")
    return path


def source(recipe: Object) -> Path:
    """Resolve the editable seed of an operator-selected model recipe."""
    seed = Path(recipe["seed"])
    if seed.suffix != ".jsonl":
        raise ValueError("Expected JSONL seed data")
    return _template_file(recipe, seed)


@dataclass(frozen=True)
class _Input:
    source: Path
    digest: str
    size: int

    def publish(self, blob: Path) -> None:
        with tempfile.NamedTemporaryFile(dir=blob.parent, delete=False) as f:
            tmp = Path(f.name)
        try:
            shutil.copyfile(self.source, tmp)
            if digest(tmp) != self.digest:
                raise ValueError("Inputs changed during synchronization")
            tmp.replace(blob)
        finally:
            tmp.unlink(missing_ok=True)


@dataclass(frozen=True)
class _Plan:
    cache: Path
    inputs: dict[Path, _Input]
    preview: Object

    @classmethod
    def build(cls, recipe: Object, draft: Path, cache: Path, target: str) -> _Plan:
        source(recipe)
        if cache.is_symlink():
            raise ValueError("Invalid snapshot cache")
        seed = Path(recipe["seed"])
        inputs: dict[Path, _Input] = {}
        missing = []
        total = 0
        images: dict[Path, Path] = {}
        if recipe["requestField"] == "image":
            from .inspection import review_rows

            rows = dataset(read_bytes(draft))
            review = review_rows(draft.parent, recipe, rows)
            if review["issues"]:
                issue = review["issues"][0]
                raise ValueError(f"Image row {issue['index'] + 1}: {issue['reason']}")
            for row in rows:
                images[Path(row["image"])] = media.resolve(draft.parent, recipe, row["image"])
        for rel in map(Path, [*recipe["files"], "model.yml", seed, *images]):
            if rel in inputs:
                continue
            path = draft if rel == seed else images.get(rel) or _template_file(recipe, rel)
            item = _Input(path, digest(path), path.stat().st_size)
            if not _cached(cache / item.digest, item.digest):
                total += item.size
                missing.append(str(rel))
            inputs[rel] = item
        manifest = [(str(k), v.digest, v.size) for k, v in sorted(inputs.items())]
        token = sha256(serialize([target, str(cache), manifest, missing]))
        return cls(
            cache,
            inputs,
            {
                "bytes": total,
                "matched": len(inputs) - len(missing),
                "files": missing,
                "token": token,
            },
        )

    def freeze(self, directory: Path) -> dict[str, str]:
        if directory.parent.is_symlink() or self.cache.is_symlink():
            raise ValueError("Invalid snapshot storage")
        self.cache.mkdir(parents=True, exist_ok=True)
        directory.mkdir(parents=True, exist_ok=False)
        pinned = {}
        for name, item in sorted(self.inputs.items()):
            blob = self.cache / item.digest
            if not _cached(blob, item.digest):
                if str(name) not in self.preview["files"]:
                    raise ValueError("Snapshot cache changed. Review the transfer again.")
                item.publish(blob)
            dest = directory / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            with blob.open("rb") as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            if digest(dest) != item.digest:
                raise ValueError("Snapshot verification failed")
            pinned[str(name)] = item.digest
        return pinned


def arguments(action: str, settings: Object) -> list[str]:
    """Build the CLI argument vector using only validated numeric overrides."""
    if action == "prepare":
        return ["prepare", "."]
    if not isinstance(settings, dict):
        raise ValueError("Invalid training settings")
    args = ["run", ".", "--until", "evaluate"]
    for field, key, limit in (
        ("epochs", "epochs", 10000),
        ("batchSize", "batch_size", 65536),
        ("loraRank", "lora.r", 4096),
        ("learningRate", "learning_rate", 1),
        ("imageSize", "image_size", 8192),
        ("brightnessPercent", "brightness_percent", 20),
        ("imageLongestEdge", "image_longest_edge", 8192),
        ("gradAccum", "grad_accum", 65536),
        ("maxInputTokens", "max_input_tokens", 1048576),
        ("saveSteps", "save_steps", 10000000),
        ("evalSteps", "eval_steps", 10000000),
        ("loraAlpha", "lora.alpha", 65536),
    ):
        value = settings.get(field)
        if value is None:
            continue
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 < value <= limit
            or (field != "learningRate" and not isinstance(value, int))
        ):
            raise ValueError(f"Invalid training parameter {field}")
        args.extend(["--set", f"training.{key}={value}"])
    return args


def location(studio: Studio, target: str) -> tuple[Path, str | None]:
    """Select a configured mount and keep the same account directory on every host."""
    if target == "local":
        return studio.root, None
    cfg = next((t for t in studio.config.get("targets", []) if t["id"] == target), None)
    if cfg is None:
        raise ValueError("Unknown target")
    root = Path(cfg["root"])
    partition = string(cfg, "partition")
    if (
        not root.is_absolute()
        or not root.is_dir()
        or not re.fullmatch(r"[a-zA-Z0-9_-]+", partition)
    ):
        raise ValueError("Remote storage unavailable or invalid Slurm partition")
    owner = root / studio.root.name
    if not studio.root.name or owner.is_symlink():
        raise ValueError("Invalid account directory")
    return owner, partition


def queue(studio: Studio, project: Path, recipe: Object, draft: Path, q: Object) -> Object:
    """Preview or freeze a dataset snapshot, then submit it once per request ID."""
    from .runs import launch

    action = string(q, "action")
    if action not in {"prepare", "train", "preview"}:
        raise ValueError("Invalid staging action")
    target = "local" if action == "prepare" else identifier(q, "target")
    root, partition = location(studio, target)
    if partition and not studio.transfer:
        raise ValueError("Cloud transfers are disabled")
    plan = _Plan.build(recipe, draft, root / "snapshots", target)
    if action == "preview":
        return plan.preview

    data = read_bytes(draft)
    if sha256(data) != plan.inputs[Path(recipe["seed"])].digest:
        raise ValueError("Inputs changed during synchronization")
    rows = dataset(data)
    if not rows or any(
        value is None or (isinstance(value, str) and not value.strip())
        for row in rows
        for value in (row.get(recipe["requestField"]), row.get(recipe["targetField"]))
    ):
        raise ValueError("Provide a request and target for every training sample.")
    key = sha256(serialize([str(project), identifier(q, "requestId")]))
    if (project / "runs" / key / "meta.json").is_file():
        return {"id": key}
    if partition and q.get("token") != plan.preview["token"]:
        raise ValueError("Review the current transfer before training")
    settings = q["settings"] if action == "train" else recipe["settings"]
    args = arguments(action, settings)
    directory = root / "work" / key
    if directory.exists():
        raise ValueError("Previous staging attempt exists. Refresh and retry with a new request.")
    run = {
        "id": key,
        "action": action,
        "target": target,
        "version": q["version"],
        "settings": settings,
        "work": key,
        "inputs": plan.freeze(directory),
        "history": [],
    }
    return launch(studio, project, run, args)
