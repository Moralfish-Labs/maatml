"""Manage project images by content hash, never by client-provided filesystem paths."""

from __future__ import annotations

import base64
import io
import re
from pathlib import Path
from typing import Any

import yaml

from .common import Object, put, read_bytes, sha256, string

MAX_IMAGE = 5 * 1024 * 1024
_PREFIX = "datasets/studio-media/"
_EXT = {"PNG": "png", "JPEG": "jpg", "WEBP": "webp"}


def capabilities(recipe: Object, model: Object | None = None) -> Object:
    """Only describe reviewed recipe inputs. Never return operator paths."""
    from .staging import _template_file

    if model is None:
        try:
            model = yaml.safe_load(read_bytes(_template_file(recipe, Path("model.yml")))) or {}
        except FileNotFoundError:
            # A missing model must not prevent recovery of a previously saved draft.
            model = {}
    training = model.get("training") or {}
    architecture = model.get("architecture")
    image = recipe["requestField"] == "image"
    modality = "text"
    if image:
        modality = "vision-language" if architecture == "vlm_sft" else "vision"
    heads = training.get("heads") or {}
    return {
        "modality": modality,
        "imageField": "image" if image else None,
        "requestField": recipe["requestField"],
        "targetField": recipe["targetField"],
        "formats": ["onnx" if architecture == "vision_multitask" else "safetensors"],
        "supportsLora": bool((training.get("lora") or {}).get("enabled", False)),
        "task": model.get("task"),
        "prompt": training.get("user_prompt", ""),
        "heads": {
            k: heads[k] for k in ("scene_labels", "shape_labels", "keypoint_names") if k in heads
        },
    }


def _image(data: bytes) -> Any:
    try:
        from PIL import Image
    except ImportError as exc:
        raise ValueError("Install Pillow on the training host to use image recipes") from exc
    if len(data) > MAX_IMAGE:
        raise ValueError("Image exceeds 5 MiB")
    try:
        im = Image.open(io.BytesIO(data), formats=list(_EXT))
        if im.width * im.height > 16_000_000 or getattr(im, "is_animated", False):
            raise ValueError("Use a still image up to 16 megapixels")
        im.load()
        return im
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("Expected a valid PNG, JPEG or WebP image") from exc


def resolve(project: Path, recipe: Object, name: str) -> Path:
    """Resolve only hash-addressed project assets or approved recipe images."""
    from .staging import _template_file

    if not isinstance(name, str) or not name or Path(name).as_posix() != name:
        raise ValueError("Invalid image reference")
    if name.startswith(_PREFIX):
        leaf = name[len(_PREFIX) :]
        if not re.fullmatch(r"[a-f0-9]{64}\.(png|jpg|webp)", leaf):
            raise ValueError("Invalid image reference")
        path = project / "media" / leaf
        if (
            path.parent.is_symlink()
            or not path.is_file()
            or sha256(read_bytes(path, MAX_IMAGE)) != path.stem
        ):
            raise ValueError("Missing or modified project image")
        return path
    if name not in recipe["files"] or Path(name).suffix.lower() not in {
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
    }:
        raise ValueError("Image is not registered in this project")
    return _template_file(recipe, Path(name))


def handle(project: Path, recipe: Object, q: Object) -> Object:
    """Import one bounded image or return a JPEG thumbnail for a gallery."""
    if recipe["requestField"] != "image":
        raise ValueError("Choose an image recipe")
    if q["action"] == "uploadMedia":
        encoded = q.get("base64")
        if not isinstance(encoded, str) or len(encoded) > ((MAX_IMAGE + 2) // 3) * 4:
            raise ValueError("Provide a base64 image up to 5 MiB")
        data = base64.b64decode(encoded, validate=True)
        im = _image(data)
        key = sha256(data)
        leaf = key + "." + _EXT[im.format]
        folder = project / "media"
        if folder.is_symlink():
            raise ValueError("Invalid media directory")
        folder.mkdir(exist_ok=True)
        path = folder / leaf
        if path.exists():
            if read_bytes(path, MAX_IMAGE) != data:
                raise ValueError("Modified project image")
        else:
            put(path, data)
        return {"sha256": key, "path": _PREFIX + leaf, "width": im.width, "height": im.height}
    name = string(q, "path")
    im = _image(read_bytes(resolve(project, recipe, name), MAX_IMAGE))
    width, height = im.size
    im.thumbnail((768, 768))
    out = io.BytesIO()
    im.convert("RGB").save(out, format="JPEG", quality=85)
    return {
        "base64": base64.b64encode(out.getvalue()).decode("ascii"),
        "path": name,
        "width": width,
        "height": height,
    }


def _coordinate(n: Any) -> bool:
    return type(n) in (float, int) and 0 <= n <= 1


def validate_annotation(target: Any, heads: Object) -> None:
    """Check normalized geometry and label ordering for vision multitask heads."""
    if not heads:
        return
    if not isinstance(target, dict):
        raise ValueError("Missing vision annotation")
    scene = target.get("scene")
    if "scene_labels" in heads and (
        not isinstance(scene, dict) or scene.get("label") not in heads["scene_labels"]
    ):
        raise ValueError("Unknown scene label")
    detections = target.get("detections", [])
    if not isinstance(detections, list):
        raise ValueError("Expected a list of detections")
    for detection in detections:
        if not isinstance(detection, dict) or detection.get("label") not in heads.get(
            "shape_labels", []
        ):
            raise ValueError("Unknown detection label")
        box = detection.get("box")
        if (
            not isinstance(box, list)
            or len(box) != 4
            or not all(map(_coordinate, box))
            or box[0] >= box[2]
            or box[1] >= box[3]
        ):
            raise ValueError("Expected a normalized box [left, top, right, bottom]")
    if "keypoint_names" in heads:
        pose = target.get("pose")
        points = pose.get("keypoints") if isinstance(pose, dict) else None
        if (
            not isinstance(points, list)
            or not all(
                isinstance(p, dict) and _coordinate(p.get("x")) and _coordinate(p.get("y"))
                for p in points
            )
            or [p.get("name") for p in points] != heads["keypoint_names"]
        ):
            raise ValueError("Check pose keypoint names, order and normalized coordinates")


def validate_image(project: Path, recipe: Object, row: Object) -> str:
    """Use content identity for overlap checks, independent of file names."""
    data = read_bytes(resolve(project, recipe, row.get("image", "")), MAX_IMAGE)
    _image(data)
    return sha256(data)


def materialize(project: Path, recipe: Object, work: Path, rows: list[Object]) -> None:
    """Stage verified independent evaluation images without replacing training inputs."""
    for row in rows:
        name = row["image"]
        data = read_bytes(resolve(project, recipe, name), MAX_IMAGE)
        if sha256(data) != row["_studioImageSha256"]:
            raise ValueError("Evaluation image changed")
        _image(data)
        parent = work
        for part in Path(name).parts[:-1]:
            parent = parent / part
            if parent.is_symlink():
                raise ValueError("Invalid image staging location")
            parent.mkdir(exist_ok=True)
        dst = work / name
        if dst.is_symlink():
            raise ValueError("Invalid image staging location")
        if dst.exists():
            if read_bytes(dst, MAX_IMAGE) != data:
                raise ValueError("Evaluation image would replace an existing input")
        else:
            put(dst, data)
