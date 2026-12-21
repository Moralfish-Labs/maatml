"""Read approved recipe fields and inspect drafts or immutable Studio snapshots."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from . import media
from .common import Object, Studio, dataset, encode, identifier, read_bytes, read_json, sha256
from .runs import _child
from .staging import _template_file, location


def _snapshot(studio: Studio, project: Path, recipe: Object, q: Object) -> Object:
    key = identifier(q, "run")
    run = read_json(_child(project, f"runs/{key}/meta.json"))
    target = identifier(run, "target")
    if target != "local" and not studio.transfer:
        raise ValueError("Remote transfers disabled")
    root, _ = location(studio, target)
    work = _child(root, "work/" + identifier(run, "work"))
    seed = recipe["seed"]
    raw = read_bytes(_child(work, seed))
    if sha256(raw) != run["version"] or run["inputs"].get(seed) != run["version"]:
        raise ValueError("Snapshot no longer matches the queued version")
    if q.get("includeRows") is True:
        return {"rows": dataset(raw), "version": run["version"]}
    splits = []
    for split in ("train", "val", "test"):
        path = _child(work, f"output/prepared/{split}.jsonl")
        if not path.exists():
            continue
        data = read_bytes(path, 32 * 1024 * 1024)
        rows = dataset(data)
        groups = Counter(str(r.get("family", "")) for r in rows if r.get("family"))
        splits.append(
            {"name": split, "count": len(rows), "families": len(groups), "hash": sha256(data)}
        )
    return {"version": run["version"], "splits": splits, "count": len(dataset(raw))}


def _schema(recipe: Object, config: Object) -> Any:
    name = config.get("schema")
    if not name or name not in recipe.get("files", []):
        return None
    from jsonschema.exceptions import SchemaError
    from jsonschema.validators import validator_for

    schema = read_json(_template_file(recipe, Path(name)))
    validator = validator_for(schema)
    try:
        validator.check_schema(schema)
    except SchemaError as exc:
        raise ValueError("Invalid target schema") from exc
    # Studio inspections are offline. Never resolve a reference over the network.
    stack = [schema]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for key, value in node.items():
                if key in {"$ref", "$dynamicRef", "$recursiveRef"} and not value.startswith("#"):
                    raise ValueError("Only local schema references are supported")
                stack.append(value)
        elif isinstance(node, list):
            stack.extend(node)
    return validator(schema)


def _review(
    rows: list[Object], recipe: Object, config: Object, project: Path, heads: Object
) -> Object:
    validator = _schema(recipe, config)
    seen: dict[str, int] = {}
    groups: dict[str, str] = {}
    benchmark_images: set[str] = set()
    benchmark = config.get("benchmark_samples")
    if recipe["requestField"] == "image" and benchmark and benchmark in recipe["files"]:
        for sample in dataset(read_bytes(_template_file(recipe, Path(benchmark)))):
            benchmark_images.add(media.validate_image(project, recipe, sample))
    issues: list[Object] = []
    counts: Counter[str] = Counter()
    for index, row in enumerate(rows):
        request = row.get(recipe["requestField"])
        target = row.get(recipe["targetField"])
        reason = ""
        if request is None or not str(request).strip() or target is None or target == "":
            reason = "Missing request or target"
        elif validator is not None:
            error = next(validator.iter_errors(target), None)
            if error:
                reason = "Invalid target · " + error.message[:180]
        key = ""
        if recipe["requestField"] == "image":
            try:
                key = media.validate_image(project, recipe, row)
                if key in benchmark_images:
                    raise ValueError("Image overlaps the frozen benchmark")
                prompt = row.get("prompt", "")
                if not isinstance(prompt, str) or len(prompt) > 16384:
                    raise ValueError("Expected a text prompt of at most 16384 characters")
                group = str(row.get(config.get("group_by") or "") or "")
                if key in groups and (not group or group != groups[key]):
                    raise ValueError("Duplicate images must stay in the same split group")
                groups[key] = group
                key += ":" + " ".join(prompt.casefold().split())
                if not reason:
                    media.validate_annotation(target, heads)
            except (OSError, ValueError) as exc:
                reason = str(exc) if isinstance(exc, ValueError) else "Image unavailable"
        elif isinstance(request, str) and request.strip():
            key = " ".join(request.casefold().split())
        if key:
            first = seen.setdefault(key, index)
            if first != index:
                reason = (reason + " · " if reason else "") + f"Duplicate of row {first + 1}"
        if reason:
            issues.append({"index": index, "reason": reason})
        label = target.get("category") if isinstance(target, dict) else target
        if isinstance(target, dict) and isinstance(target.get("scene"), dict):
            label = target["scene"].get("label")
        if isinstance(label, (int, str)):
            counts[str(label)[:70]] += 1
    return {
        "issues": issues[:100],
        "issueCount": len(issues),
        "schemaChecked": validator is not None,
        "categories": counts.most_common(20),
    }


def inspect_project(studio: Studio, project: Path, recipe: Object, q: Object) -> Object:
    """Resolve recipe paths exclusively from operator configuration."""
    if "run" in q:
        return _snapshot(studio, project, recipe, q)
    if "rows" in q:
        return review_rows(project, recipe, dataset(encode(q["rows"])))
    return recipe_summary(recipe)


def review_rows(project: Path, recipe: Object, rows: list[Object]) -> Object:
    """Apply identical schema and media validation in the editor and at queue time."""
    model = yaml.safe_load(read_bytes(_template_file(recipe, Path("model.yml"))))
    return _review(
        rows, recipe, model.get("dataset", {}), project, media.capabilities(recipe, model)["heads"]
    )


def recipe_summary(recipe: Object) -> Object:
    """Expose the safe display fields only, never host paths or plugin arguments."""
    model = yaml.safe_load(read_bytes(_template_file(recipe, Path("model.yml"))))
    config = model.get("dataset", {})
    training = model.get("training") or {}
    available = {
        "imageSize": training.get("image_size")
        if model.get("architecture") == "vision_multitask"
        else None,
        "imageLongestEdge": training.get("image_longest_edge"),
        "gradAccum": training.get("grad_accum"),
        "maxInputTokens": None
        if model.get("architecture") == "vlm_sft"
        else training.get("max_input_tokens"),
        "saveSteps": training.get("save_steps"),
        "evalSteps": training.get("eval_steps"),
        "loraAlpha": (training.get("lora") or {}).get("alpha"),
    }
    return {
        "advanced": {k: v for k, v in available.items() if type(v) is int and v > 0},
        "precision": training.get("precision"),
        "model": Path(str(model.get("base_model") or model.get("model_id") or "Default")).name,
        **media.capabilities(recipe, model),
        "architecture": model.get("architecture"),
        "gates": model.get("evaluation", {}).get("gates", {}),
        "ratios": config.get("split_ratios"),
        "group": config.get("group_by"),
    }
