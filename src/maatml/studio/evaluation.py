"""Immutable evaluation populations and per-job predictions for Studio."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import yaml

from . import media
from .common import (
    MAX_DATA,
    Object,
    dataset,
    encode,
    identifier,
    put,
    read_bytes,
    read_json,
    records,
    safe_relative,
    serialize,
    sha256,
    string,
    write_json,
)
from .staging import _template_file, digest


def child(root: Path, name: str) -> Path:
    relative = Path(name)
    if not safe_relative(relative):
        raise ValueError("Invalid relative path")
    path = root
    for component in relative.parts:
        path /= component
        if path.is_symlink():
            raise ValueError("Artifact links are not allowed")
    return path


def _key(request: Any) -> str:
    if isinstance(request, str):
        return " ".join(request.casefold().split())
    return json.dumps(request, sort_keys=True)


def sets(project: Path) -> list[Object]:
    return records(child(project, "evaluation-sets"))


def save(project: Path, recipe: Object, q: Object) -> Object:
    """Freeze recipe inputs and scoring labels. Ignore user-supplied split metadata."""
    from .inspection import _schema

    name = string(q, "name").strip()
    model = yaml.safe_load(read_bytes(_template_file(recipe, Path("model.yml"))))
    validator = _schema(recipe, model.get("dataset", {}))
    if validator is not None and model.get("task") == "support_ticket_triage":
        # Exact match compares the three structured labels. A reference summary
        # is optional, but a provided summary must still satisfy the schema.
        schema = validator.schema
        required = [field for field in schema.get("required", []) if field != "summary"]
        validator = validator.evolve(schema={**schema, "required": required})
    goal = q.get("exactGoal")
    if goal is not None and (type(goal) not in (int, float) or not 0 < goal <= 100):
        raise ValueError("Exact match goal must be above zero and at most 100")
    request_field, target_field = recipe["requestField"], recipe["targetField"]
    rows: list[Object] = []
    seen = set()
    for i, sample in enumerate(dataset(encode(q["rows"])), 1):
        request = sample.get(recipe["requestField"])
        expected = sample.get(recipe["targetField"])
        key = _key(request)
        if not request or not key or expected is None or expected in ("", {}, []):
            raise ValueError(f"Missing request or target at row {i}")
        if validator is not None:
            error = next(validator.iter_errors(expected), None)
            if error is not None:
                raise ValueError(f"Invalid target at row {i}: {error.message[:180]}")
        row = {"sample_id": f"evaluation-{i}", request_field: request, target_field: expected}
        if request_field == "image":
            if not isinstance(request, str):
                raise ValueError(f"Invalid image reference at row {i}")
            fingerprint = media.validate_image(project, recipe, sample)
            media.validate_annotation(expected, (model.get("training") or {}).get("heads") or {})
            row["_studioImageSha256"] = fingerprint
            prompt = sample.get("prompt", "")
            if not isinstance(prompt, str):
                raise ValueError(f"Invalid prompt at row {i}")
            if prompt.strip():
                row["prompt"] = prompt
            if (model.get("evaluation") or {}).get("metrics") == "vision_vlm":
                # These labels are used by the VLM scorer, separately from the description.
                gt = sample.get("gt")
                if (
                    not isinstance(gt, dict)
                    or not all(
                        isinstance(gt.get(k), str) and gt[k].strip()
                        for k in ("scene", "arms", "stance")
                    )
                    or not isinstance(gt.get("shape_counts"), dict)
                    or any(type(v) is not int or v < 1 for v in gt["shape_counts"].values())
                ):
                    raise ValueError(f"Check gt scene, shape_counts, arms and stance at row {i}")
                row["gt"] = {k: gt[k] for k in ("scene", "arms", "stance", "shape_counts")}
            key = fingerprint + ":" + _key(prompt)
        if key in seen:
            raise ValueError(f"Duplicate evaluation request at row {i}")
        seen.add(key)
        if isinstance(expected, dict) and "category" in expected:
            row["category"] = expected["category"]
        rows.append(row)
    if not rows:
        raise ValueError("Provide evaluation samples")
    raw = encode(rows)
    key = sha256(raw)
    for existing in sets(project):
        if existing["id"] == key:
            if goal is not None and existing.get("exactGoal") != goal:
                raise ValueError("The same test set already exists with a different review goal")
            return existing
        if existing["name"].casefold() == name.casefold():
            raise ValueError("Choose a new name for changed evaluation data")
    path = child(project, f"evaluation-sets/{key}")
    path.mkdir(parents=True)
    put(path / "rows.jsonl", raw)
    meta = {
        "id": key,
        "name": name,
        "count": len(rows),
        "bytes": len(raw),
        "requestField": request_field,
        "targetField": target_field,
        "exactGoal": goal,
        "created": time.time_ns() // 1000000,
    }
    write_json(path / "meta.json", meta)
    return meta


def _stage(project: Path, output: Path, key: str, run: Object, recipe: Object | None) -> str:
    raw = read_bytes(child(project, f"evaluation-sets/{key}/rows.jsonl"))
    if sha256(raw) != key:
        raise ValueError("Evaluation set has changed")
    training = dataset(read_bytes(child(output, "prepared/train.jsonl"), 4 * MAX_DATA))
    meta = read_json(child(project, f"evaluation-sets/{key}/meta.json"))
    field = meta.get("requestField", "request")
    run.update(requestField=field, targetField=meta.get("targetField", "expected_output"))
    rows = dataset(raw)
    if field == "image":
        if not recipe or recipe.get("requestField") != field:
            raise ValueError("Missing image recipe")
        seen = {digest(child(output.parent, row[field])) for row in training}
        for i, row in enumerate(rows, 1):
            fingerprint = digest(media.resolve(project, recipe, row[field]))
            if fingerprint != row["_studioImageSha256"]:
                raise ValueError(f"Evaluation image changed at row {i}")
            if fingerprint in seen:
                raise ValueError(f"Evaluation image {i} overlaps the frozen training set")
        media.materialize(project, recipe, output.parent, rows)
        for row in rows:
            if digest(child(output.parent, row[field])) != row["_studioImageSha256"]:
                raise ValueError("Evaluation image changed during staging")
    else:
        seen = {_key(row[field] if field in row else row["request"]) for row in training}
        for i, row in enumerate(rows, 1):
            if _key(row[field]) in seen:
                raise ValueError(f"Evaluation row {i} overlaps the frozen training set")
    split = "studio-" + key
    path = child(output, f"prepared/{split}.jsonl")
    if not path.exists():
        put(path, raw)
    elif sha256(read_bytes(path)) != key:
        raise ValueError("Prepared evaluation set has changed")
    return split


def arguments(
    project: Path, output: Path, q: Object, run: Object, recipe: Object | None = None
) -> list[str]:
    from .exports import _regular_tree, verify_export

    checkpoint = identifier(q, "checkpoint")
    exported = q.get("useExport") is True
    key = "" if q.get("evaluationSet", "") == "" else identifier(q, "evaluationSet")
    if key and run["target"] != "local" and q.get("confirmTransfer") is not True:
        raise ValueError("Confirm the evaluation set transfer first")
    if exported:
        verify_export(output, q)
        model = f"./output/export/{checkpoint}"
    else:
        folder = child(output, f"checkpoints/{checkpoint}")
        if (
            checkpoint.startswith("-")
            or (output.parent / checkpoint).exists()
            or not folder.is_dir()
        ):
            raise ValueError("Checkpoint unavailable")
        _regular_tree(folder)
        model = checkpoint
    if recipe:
        run.update(requestField=recipe["requestField"], targetField=recipe["targetField"])
    split = _stage(project, output, key, run, recipe) if key else "test"
    dest = child(output, f"studio-evaluations/{run['id']}")
    dest.mkdir(parents=True)
    run.update(
        checkpoint=checkpoint,
        evaluationSet=key,
        useExport=exported,
        sourceRun=q["run"],
        split=split,
    )
    return [
        "evaluate",
        ".",
        "--checkpoint",
        model,
        "--split",
        split,
        "--gate",
        "--cache",
        "--no-record-gates",
        "--out",
        f"./output/studio-evaluations/{run['id']}",
    ]


def report_dir(output: Path, run: Object) -> Path:
    if run["action"] == "evaluate" and "split" in run:
        return child(output, f"studio-evaluations/{identifier(run, 'id')}")
    if run["action"] == "export" and run.get("parity"):
        return child(output, f"studio-parity/{identifier(run, 'checkpoint')}")
    return child(output, "eval")


def cache_file(output: Path, run: Object) -> Path:
    name = identifier(run, "checkpoint")
    split = identifier(run, "split")
    if split != "test":
        name += "." + split
    return child(report_dir(output, run), name + ".predictions.jsonl")


def _match(expected: Any, predicted: Any) -> bool:
    fields = ("category", "team", "priority")
    if isinstance(expected, dict) and all(f in expected for f in fields):
        return isinstance(predicted, dict) and all(expected[f] == predicted.get(f) for f in fields)
    return expected == predicted


def predictions(output: Path, run: Object, q: Object) -> Object:
    """Join the redacted prediction cache to its fingerprinted population in original order."""
    offset = q.get("offset", 0)
    if type(offset) is not int or offset < 0:
        raise ValueError("Invalid offset")
    split = identifier(run, "split")
    raw = read_bytes(child(output, f"prepared/{split}.jsonl"), 4 * MAX_DATA)
    samples = dataset(raw)
    cache = cache_file(output, run)
    if not cache.is_file():
        raise ValueError("No predictions available. Evaluate this model first.")
    rows: list[Object] = []
    size = 0
    with cache.open("rb") as stream:
        header = json.loads(stream.readline(MAX_DATA))
        if header["split_sha256"] != sha256(raw) or header["n"] != len(samples):
            raise ValueError("The evaluation population no longer matches the predictions")
        for i, sample in enumerate(samples):
            line = stream.readline(MAX_DATA)
            if not line.endswith(b"\n"):
                raise ValueError("Incomplete or oversized prediction")
            if i < offset:
                continue
            result = json.loads(line)
            if result["sample_id"] != sample["sample_id"]:
                raise ValueError("Prediction sample ID does not match")
            expected = sample[run.get("targetField", "expected_output")]
            field = run.get("requestField", "request")
            predicted = result["parsed"]
            valid = result["ok"] is True
            row = {
                "id": sample["sample_id"],
                "request": sample[field],
                **(
                    {"image": sample[field], "prompt": sample.get("prompt")}
                    if field == "image"
                    else {}
                ),
                "expected": expected,
                "predicted": predicted,
                "valid": valid,
                "match": valid and _match(expected, predicted),
                "errors": result.get("errors", []),
                "output": result.get("output"),
            }
            size += len(serialize(row))
            if size > 2 * 1024 * 1024:
                if not rows:
                    raise ValueError("Prediction exceeds the display size limit")
                break
            rows.append(row)
            if len(rows) == 200:
                break
    end = offset + len(rows)
    return {"rows": rows, "nextOffset": end if end < len(samples) else None, "total": len(samples)}
