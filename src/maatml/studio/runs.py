"""Bind Studio runs to Flow jobs and preserve each run's evidence across recovery."""

from __future__ import annotations

import base64
import os
from pathlib import Path

from ..training.checkpoint_snapshot import READY_FILE, READY_KIND, verify_sft_checkpoint
from . import evaluation, exports, inference
from .common import (
    Object,
    Studio,
    identifier,
    new_id,
    read_json,
    records,
    string,
    write_json,
)
from .evaluation import child as _child
from .staging import arguments, digest, location

_ARTIFACT_DIRS = ("checkpoints", "export")
_TERMINAL = ("succeeded", "failed", "interrupted", "cancelled")
_REQUIRED = {"trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth"}


def _walk(directory: Path, files: list[Path], depth: int = 0) -> None:
    if depth > 16 or not directory.exists():
        return
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("Expected a regular directory")
    with os.scandir(directory) as entries:
        for entry in entries:
            if len(files) >= 4096:
                break
            if entry.is_file(follow_symlinks=False):
                files.append(Path(entry.path))
            elif entry.is_dir(follow_symlinks=False):
                _walk(Path(entry.path), files, depth + 1)


def artifacts(output: Path) -> list[Path]:
    files: list[Path] = []
    for folder in _ARTIFACT_DIRS:
        _walk(output / folder, files)
    return sorted(files)


def _download(output: Path, q: Object) -> Object:
    name = q.get("name")
    if not isinstance(name, str):
        raise ValueError("Missing artifact name")
    parts = Path(name).parts
    if not parts or parts[0] not in _ARTIFACT_DIRS:
        raise ValueError("Invalid artifact name")
    path = _child(output, name)
    if not path.is_file() or not path.resolve().is_relative_to(output.resolve()):
        raise ValueError("Unknown model artifact")
    offset = q.get("offset")
    if type(offset) is not int or offset < 0:
        raise ValueError("Invalid offset")
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if offset > size:
            raise ValueError("Invalid file offset")
        stream.seek(offset)
        # Keep the encoded chunk below the host's result cap.
        data = stream.read(2 * 1024 * 1024)
    return {"base64": base64.b64encode(data).decode("ascii"), "eof": offset + len(data) >= size}


def checkpoint(files: list[Path], verify: bool) -> Path | None:
    """Check readiness while browsing. Verify every manifest hash before recovery."""
    best = None
    highest = -1
    for marker in files:
        if marker.name != READY_FILE:
            continue
        directory = marker.parent
        try:
            manifest = read_json(marker)
            if not isinstance(manifest, dict) or manifest.get("kind") != READY_KIND:
                continue
            step = manifest.get("step")
            hashes = manifest.get("files")
            if (
                type(step) is not int
                or step < 0
                or step < highest
                or directory.name != f"checkpoint-{step}"
                or not isinstance(hashes, dict)
                or not _REQUIRED.issubset(hashes)
            ):
                continue
            spec_hash = manifest.get("spec_hash")
            if not isinstance(spec_hash, str) or not spec_hash:
                continue
            if verify:
                verify_sft_checkpoint(directory, step, spec_hash)
        except (OSError, ValueError):
            continue
        highest, best = step, directory
    return best


def _optional_json(path: Path) -> Object | None:
    try:
        value = read_json(path)
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _update_outputs(work: Path, run: Object) -> None:
    output = work / "output"
    if output.is_symlink() or (output.exists() and not output.is_dir()):
        raise ValueError("Invalid output")
    if run["action"] == "infer":
        run["files"] = []
        if run.get("status") == "succeeded":
            key = identifier(run, "id")
            run["inference"] = read_json(_child(output, f"studio-inference/{key}/result.json"))
        return
    files = artifacts(output)
    run["files"] = [
        {"name": path.relative_to(output).as_posix(), "size": path.stat().st_size} for path in files
    ]
    run["canResume"] = (
        run["action"] in ("train", "resume")
        and run["status"] in ("interrupted", "failed", "cancelled")
        and checkpoint(files, False) is not None
    )
    reports: list[Path] = []
    _walk(evaluation.report_dir(output, run), reports)
    if run["action"] == "evaluate" and "split" in run:
        run["hasPredictions"] = evaluation.cache_file(output, run).is_file()
    fields = ("metrics", "gates", "passed", "n", "slices", "per_class", "latency_ms", "counts")
    for path in sorted(reports, key=lambda p: p.stat().st_mtime_ns, reverse=True):
        if path.suffix != ".json":
            continue
        report = _optional_json(path)
        if report and "metrics" in report:
            extras = report.get("extras")
            run["report"] = {key: report.get(key) for key in fields}
            run["report"]["benchmark_sha256"] = (
                extras.get("split_sha256") if isinstance(extras, dict) else None
            )
            break


def launch(studio: Studio, project: Path, run: Object, args: list[str]) -> Object:
    key = identifier(run, "id")
    root, partition = location(studio, identifier(run, "target"))
    work_id = identifier(run, "work")
    work = _child(root, f"work/{work_id}")
    if not work.is_dir():
        raise ValueError("Training directory unavailable")
    meta = _child(project, f"runs/{key}")
    meta.mkdir(parents=True, exist_ok=True)
    if args[0] == "run":
        args = [*args, "--progress-file", str(work / f"progress-{key}.json")]
    binary = "maatml"
    if partition is not None:
        if not studio.transfer:
            raise ValueError("Remote transfers disabled")
        args = [f"--partition={partition}", "--ntasks=1", binary, *args]
        binary = "srun"
    job = studio.jobs.submit(
        bin=binary,
        args=args,
        cwd=str(work),
        resumeKey=f"maatml:{key}",
        lockKey=f"maatml:{work_id}",
    )
    write_json(meta / "meta.json", {**run, "job": job["id"], "created": job["startedAt"]})
    return {"id": key}


def _progress(path: Path, view: Object) -> None:
    progress = _optional_json(path)
    if progress is None:
        return
    if type(progress.get("metricValue")) in (int, float):
        history = view.get("history")
        if not isinstance(history, list):
            raise ValueError("Missing history")
        point = {key: progress.get(key) for key in ("step", "metricName", "metricValue")}
        if not history or history[-1] != point:
            view["history"] = [*history[-255:], point]
    view["progress"] = progress


def _view(studio: Studio, project: Path, run: Object) -> Object:
    key = identifier(run, "id")
    cache = _child(project, f"runs/{key}/result.json")
    view = _optional_json(cache) or run.copy()
    # Follow-up jobs share this work directory. Keep evidence for finished jobs frozen.
    if view.get("status") in _TERMINAL and "files" in view:
        return view
    job = identifier(run, "job")
    record = studio.jobs.get(job)
    view["status"] = record["status"] if record is not None else "interrupted"
    if record and (code := record.get("exitCode")):
        view["error"] = f"MaatML exited with code {code}. See Flow job {job}."
    target = identifier(run, "target")
    if target != "local" and not studio.transfer:
        return view
    try:
        root, _ = location(studio, target)
    except (OSError, ValueError):
        return view
    work = _child(root, f"work/{identifier(run, 'work')}")
    if work.is_dir():
        _progress(work / f"progress-{key}.json", view)
        try:
            _update_outputs(work, view)
        except (OSError, ValueError):
            view["error"] = "The training output directory is unavailable."
        else:
            write_json(cache, view)
    return view


def runs(studio: Studio, project: Path) -> list[Object]:
    views = [_view(studio, project, run) for run in records(_child(project, "runs"))]
    for view in views:
        view.pop("inputs", None)
    return views


def followup(studio: Studio, project: Path, q: Object) -> Object:
    source = identifier(q, "run")
    run = read_json(_child(project, f"runs/{source}/meta.json"))
    action = string(q, "action")
    job = identifier(run, "job")
    if action == "cancelTraining":
        if run["action"] not in {"train", "resume"}:
            raise ValueError("Expected a training run")
        studio.jobs.cancel(job)
        return {"id": source}
    if action == "stop":
        if run["action"] != "serve":
            raise ValueError("Expected a serving run")
        studio.jobs.cancel(job)
        return {"id": source}
    if run["target"] != "local" and not studio.transfer:
        raise ValueError("Remote transfers disabled")
    root, _ = location(studio, identifier(run, "target"))
    work = _child(root, f"work/{identifier(run, 'work')}")
    output = _child(work, "output")
    if not output.is_dir():
        raise ValueError("Output unavailable")
    if action == "predictions":
        return evaluation.predictions(output, run, q)
    if action == "verify":
        return exports.verify_export(output, q)
    if action == "download":
        if q.get("bundle") is True:
            return exports.bundle_chunk(output, q)
        return _download(output, q)
    if action not in ("resume", "evaluate", "export", "serve", "infer"):
        raise ValueError("Unknown studio operation")
    record = studio.jobs.get(job)
    if record is None:
        raise ValueError("Missing job")
    if record["status"] in ("running", "cancelling") or run["action"] == "prepare":
        raise ValueError("Select a finished training run")
    if not isinstance(run.get("inputs"), dict):
        raise ValueError("Missing snapshot")
    for name, sha in run["inputs"].items():
        if digest(_child(work, name)) != sha:
            raise ValueError("Training inputs changed")
    args = [action, "."]
    if action == "resume":
        if run["action"] not in ("train", "resume") or record["status"] == "succeeded":
            raise ValueError("Only interrupted training can be resumed")
        saved = checkpoint(artifacts(output), True)
        if saved is None:
            raise ValueError("No verified checkpoint")
        args = [*arguments(action, run["settings"]), "--resume", str(saved)]
    next_run = {key: run[key] for key in ("target", "version", "settings", "work", "inputs")}
    next_run.update(id=new_id(), action=action, history=[])
    if action in ("evaluate", "infer"):
        from . import _recipe

        recipe = _recipe(studio, identifier(read_json(project / "meta.json"), "template"))
        if action == "infer":
            if record["status"] != "succeeded":
                raise ValueError("Select a successful export")
            args = inference.arguments(project, output, q, run, next_run, recipe)
        else:
            args = evaluation.arguments(project, output, q, next_run, recipe)
    if action == "export":
        args = exports.export_arguments(output, q)
        next_run.update(
            checkpoint=q["checkpoint"], sourceRun=source, parity="--parity-prepared" in args
        )
    return launch(studio, project, next_run, args)
