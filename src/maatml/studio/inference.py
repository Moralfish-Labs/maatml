"""One private, unlabeled input against a verified local export."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import exports, media
from .common import Object, identifier, read_json, serialize, sha256, write_json
from .evaluation import child
from .staging import digest


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or len(value.encode()) > 16384:
        raise ValueError("Provide nonempty input up to 16 KiB")
    return value


def arguments(
    project: Path, output: Path, q: Object, source: Object, run: Object, recipe: Object
) -> list[str]:
    checkpoint = identifier(q, "checkpoint")
    if (
        source["action"] != "export"
        or source["target"] != "local"
        or source.get("checkpoint") != checkpoint
    ):
        raise ValueError("Select the matching local export")
    value = _text(q.get("input"))
    request = {"input": value, "checkpoint": checkpoint, "field": recipe["requestField"]}
    if q.get("prompt") not in (None, ""):
        if media.capabilities(recipe)["modality"] != "vision-language":
            raise ValueError("Only vision-language recipes accept an image prompt")
        request["prompt"] = _text(q["prompt"])
    request["version"] = exports.verify_export(output, q)["version"]
    if request["field"] == "image":
        row = {"image": value}
        request["imageDigest"] = media.validate_image(project, recipe, row)
        row["_studioImageSha256"] = request["imageDigest"]
        media.materialize(project, recipe, output.parent, [row])
    key = identifier(run, "id")
    folder = child(output, f"studio-inference/{key}")
    folder.mkdir(mode=0o700, parents=True)
    write_json(folder / "input.json", request)
    run.update(checkpoint=checkpoint, sourceRun=q["run"])
    return [
        "infer",
        ".",
        "--checkpoint",
        checkpoint,
        "--request-id",
        key,
        "--sha256",
        sha256(serialize(request)),
    ]


def predict(md: Any, checkpoint: str, request_id: str, fingerprint: str) -> None:
    """Load the selected export locally, without changing scored populations."""
    from ..device import resolve_device
    from ..evaluation import predictors as _predictors  # noqa: F401  register built-ins
    from ..registry import PREDICTORS

    output = child(md.model_dir, "output")
    key = identifier({"id": request_id}, "id")
    folder = child(output, f"studio-inference/{key}")
    request = read_json(folder / "input.json")
    if sha256(serialize(request)) != fingerprint or request.get("checkpoint") != checkpoint:
        raise ValueError("Inference request changed")
    version = exports.verify_export(output, {"checkpoint": checkpoint})["version"]
    if version != request["version"]:
        raise ValueError("Export changed before inference")
    value = _text(request["input"])
    row = {request["field"]: value}
    if request["field"] == "image" and digest(child(md.model_dir, value)) != request["imageDigest"]:
        raise ValueError("Inference image changed")
    if "prompt" in request:
        row["prompt"] = _text(request["prompt"])
    name = (md.evaluation or {}).get("predictor") or md.architecture
    predictor = PREDICTORS.require(str(name))
    if isinstance(predictor, type):
        predictor = predictor()
    predictor.setup(
        child(output, f"export/{checkpoint}"),
        model_def=md,
        device=resolve_device("auto"),
        max_input_tokens=md.packaging.max_input_tokens,
    )
    result = predictor.predict(row)
    if not isinstance(result, str) or len(result.encode()) > 128 * 1024:
        raise ValueError("Invalid or oversized prediction")
    write_json(
        folder / "result.json",
        {
            "input": value,
            "output": result,
            **({"prompt": request["prompt"]} if "prompt" in request else {}),
        },
    )
