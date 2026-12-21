"""Manage Studio projects through a trusted host's JSON lines interface."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

from . import documents, evaluation, inspection, media, runs, staging
from .common import (
    Host,
    Object,
    Studio,
    dataset,
    encode,
    identifier,
    new_id,
    put,
    read_bytes,
    read_json,
    receive,
    records,
    send,
    sha256,
    string,
    write_json,
)


def _recipe(studio: Studio, key: str) -> Object:
    for recipe in studio.config["templates"]:
        if recipe["id"] == key:
            return recipe
    raise ValueError("Template unavailable")


def _dispatch(studio: Studio, q: Object, action: str) -> Any:
    projects = studio.root / "projects"
    if action == "list":
        targets = [{"id": "local", "name": "Local Flow engine", "remote": False}]
        if studio.transfer:
            targets.extend(
                {"id": t["id"], "name": t["name"], "remote": True}
                for t in studio.config.get("targets", [])
            )
        return {
            "projects": records(projects),
            "studioProtocol": 3,
            "targets": targets,
            "templates": [
                {"id": t["id"], "name": t["name"], **media.capabilities(t)}
                for t in studio.config["templates"]
            ],
        }
    if action == "recipe":
        recipe = _recipe(studio, identifier(q, "template"))
        return inspection.recipe_summary(recipe)
    if action == "create":
        recipe = _recipe(studio, identifier(q, "template"))
        name = string(q, "name")
        raw = b"" if q.get("empty") is True else read_bytes(staging.source(recipe))
        dataset(raw)
        project = projects / new_id()
        project.mkdir()
        put(project / "draft.jsonl", raw)
        meta = {
            "name": name,
            "id": project.name,
            "template": recipe["id"],
            "created": time.time_ns() // 1_000_000,
        }
        write_json(project / "meta.json", meta)
        return meta

    project = projects / identifier(q, "project")
    if project.is_symlink():
        raise ValueError("Invalid project")
    meta = read_json(project / "meta.json")
    if action == "document" or (action == "download" and q.get("document") is True):
        return documents.document(studio, project, q)
    # Retiring a template must leave the server stoppable and exports readable.
    if action in {"stop", "cancelTraining", "download", "verify", "predictions"}:
        return runs.followup(studio, project, q)
    recipe = _recipe(studio, identifier(meta, "template"))
    if action in {"uploadMedia", "previewMedia"}:
        return media.handle(project, recipe, q)
    if action == "inspect":
        return inspection.inspect_project(studio, project, recipe, q)
    if action == "saveEvaluation":
        return evaluation.save(project, recipe, q)
    draft = project / "draft.jsonl"
    raw = read_bytes(draft)
    version = sha256(raw)
    if action in {"save", "prepare", "preview", "train"} and q.get("version") != version:
        raise ValueError("The dataset changed. Reopen the project before continuing.")
    if action == "save":
        data = encode(q["rows"])
        put(draft, data)
        return {"version": sha256(data)}
    if action == "open":
        history = runs.runs(studio, project)
        serving = next(
            (r["id"] for r in history if r["action"] == "serve" and r["status"] == "running"), None
        )
        return {
            **meta,
            "serving": serving,
            "runs": history,
            "evaluationSets": evaluation.sets(project),
            "settings": recipe["settings"],
            **media.capabilities(recipe),
            "rows": dataset(raw),
            "version": version,
        }
    if action in {"preview", "train", "prepare"}:
        return staging.queue(studio, project, recipe, draft, q)
    if action in {"serve", "resume", "evaluate", "export", "infer"}:
        return runs.followup(studio, project, q)
    raise ValueError("Unknown studio operation")


def execute(message: Object) -> Any:
    home = Path(message["home"])
    owner = message["owner"]
    if not home.is_absolute() or not re.fullmatch("[a-f0-9]{64}", owner):
        raise ValueError("Invalid studio owner or data directory")
    request = message["request"]
    if not isinstance(request, dict):
        raise ValueError("Invalid studio request")
    action = string(request, "action")
    expected = "read"
    if action in {"train", "prepare", "resume", "evaluate", "serve", "export", "infer"}:
        expected = "submit"
    elif action in {"stop", "cancelTraining"}:
        expected = "cancel"
    if message["mode"] != expected:
        raise ValueError("This studio action requires a different host authorization")
    try:
        config = read_json(home / "maatml.json")
    except (OSError, ValueError) as exc:
        raise ValueError("Configure trusted project templates in maatml.json.") from exc
    studio = Studio(home / "maatml" / owner, config, message["transfer"] is True, Host())
    if os.name != "posix":
        raise RuntimeError("Studio requires POSIX file locks")
    import fcntl

    for folder in (studio.root.parent, studio.root, studio.root / "projects"):
        if folder.is_symlink():
            raise ValueError("Invalid studio storage")
        folder.mkdir(mode=0o700, exist_ok=True)
    if (studio.root / ".lock").is_symlink():
        raise ValueError("Invalid studio lock")
    with (studio.root / ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _dispatch(studio, request, action)


def main() -> None:
    """Serve one request, reserving stdout for protocol messages."""
    try:
        send({"op": "done", "result": execute(receive())})
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, OverflowError) as exc:
        send({"op": "error", "error": str(exc)})
