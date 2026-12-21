"""Read-only downloads of saved Studio evidence. Clients never supply file paths."""

from __future__ import annotations

import base64
import hashlib
from collections.abc import Iterator
from pathlib import Path

from . import evaluation
from .common import Object, Studio, identifier, read_bytes, read_json, serialize
from .staging import location

_CHUNK = 2 * 1024 * 1024


def _content(studio: Studio, project: Path, q: Object, kind: str) -> Iterator[bytes]:
    if kind == "draft":
        yield read_bytes(project / "draft.jsonl")
        return
    key = identifier(q, "run")
    directory = evaluation.child(project, f"runs/{key}")
    if kind == "report":
        # Serve the same frozen report as the UI even if the remote mount has gone away.
        result = read_json(directory / "result.json")
        if not result.get("report"):
            raise ValueError("No evaluation report available")
        fields = (
            "id",
            "action",
            "sourceRun",
            "checkpoint",
            "version",
            "settings",
            "target",
            "status",
            "split",
            "evaluationSet",
            "useExport",
            "report",
        )
        yield serialize({field: result[field] for field in fields if field in result}) + b"\n"
        return
    run = read_json(directory / "meta.json")
    target = identifier(run, "target")
    if target != "local" and not studio.transfer:
        raise ValueError("Remote transfers disabled")
    root, _ = location(studio, target)
    output = evaluation.child(root, f"work/{identifier(run, 'work')}/output")
    offset = 0
    while True:
        page = evaluation.predictions(output, run, {"offset": offset})
        for row in page["rows"]:
            if kind == "predictions" or not row["match"]:
                yield serialize(row) + b"\n"
        offset = page["nextOffset"]
        if offset is None:
            break


def document(studio: Studio, project: Path, q: Object) -> Object:
    """Bind the entire content to each range, without retaining another copy of tickets."""
    kind = identifier(q, "kind")
    if kind not in {"draft", "report", "predictions", "errors"}:
        raise ValueError("Unknown document kind")
    source = project.name if kind == "draft" else identifier(q, "run")
    suffix = "json" if kind == "report" else "jsonl"
    name = f"maatml-{kind}-{source[:12]}.{suffix}"
    downloading = q["action"] == "download"
    offset = q.get("offset", 0)
    if type(offset) is not int or offset < 0:
        raise ValueError("Invalid document offset")
    if downloading and q.get("name") != name:
        raise ValueError("Invalid document name")
    size = 0
    data = bytearray()
    digest = hashlib.sha256()
    for block in _content(studio, project, q, kind):
        digest.update(block)
        if downloading and size < offset + _CHUNK and size + len(block) > offset:
            data.extend(block[max(offset - size, 0) : offset + _CHUNK - size])
        size += len(block)
    version = digest.hexdigest()
    if not downloading:
        return {"name": name, "size": size, "version": version}
    if q.get("version") != version:
        raise ValueError("The document changed. Request it again.")
    if offset > size:
        raise ValueError("Invalid document offset")
    return {
        "base64": base64.b64encode(data).decode("ascii"),
        "total": size,
        "eof": offset + len(data) == size,
    }
