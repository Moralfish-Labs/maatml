"""The document API reads saved project data and binds chunks to the caller's version."""

import base64
import json

import pytest
from test_studio_provider import OWNER, call, create, requires_posix

from maatml.studio.common import encode, sha256


@pytest.fixture
def project(tmp_path):
    (tmp_path / "seed.jsonl").write_text('{"input":"one","label":true}\n')
    template = {
        "name": "demo",
        "id": "demo",
        "path": str(tmp_path),
        "files": [],
        "seed": "seed.jsonl",
        "requestField": "input",
        "targetField": "label",
        "settings": {},
    }
    project = create(tmp_path, template)
    root = tmp_path / "maatml" / OWNER
    return {"project": project["project"]}, root


@requires_posix
def test_version_and_two_megabyte_chunks(tmp_path, project):
    request, root = project
    draft = root / "projects" / request["project"] / "draft.jsonl"
    data = encode([{"input": "x" * (2 * 1024 * 1024), "label": True}])
    draft.write_bytes(data)
    descriptor, _ = call(tmp_path, {**request, "action": "document", "kind": "draft"})
    assert descriptor["size"] == len(data) and descriptor["version"] == sha256(data)
    chunk = {
        **request,
        **descriptor,
        "action": "download",
        "document": True,
        "kind": "draft",
        "offset": 0,
    }
    first, _ = call(tmp_path, chunk)
    second, _ = call(tmp_path, {**chunk, "offset": 2 * 1024 * 1024})
    assert not first["eof"] and second["eof"] and second["total"] == len(data)
    assert base64.b64decode(first["base64"]) + base64.b64decode(second["base64"]) == data
    for change in (
        {"offset": -1},
        {"offset": True},
        {"offset": len(data) + 1},
        {"name": "../etc/passwd"},
    ):
        call(tmp_path, {**chunk, **change}, error=True)
    draft.write_bytes(b"{}\n")
    reason, _ = call(tmp_path, chunk, error=True)
    assert "changed" in reason


@requires_posix
def test_immutable_reports_and_error_exports(tmp_path, project):
    request, root = project
    run = {
        "action": "evaluate",
        "target": "local",
        "id": "e",
        "work": "train",
        "checkpoint": "ck",
        "split": "test",
    }
    directory = root / "projects" / request["project"] / "runs/e"
    directory.mkdir(parents=True)
    (directory / "meta.json").write_text(json.dumps(run))
    result = {**run, "inputs": {"secret": "excluded"}, "report": {"n": 2}}
    (directory / "result.json").write_text(json.dumps(result))
    out = root / "work/train/output"
    (out / "prepared").mkdir(parents=True)
    data = encode(
        [{"sample_id": str(i), "request": f"Question {i}", "expected_output": i} for i in range(2)]
    )
    (out / "prepared/test.jsonl").write_bytes(data)
    reports = out / "studio-evaluations/e"
    reports.mkdir(parents=True)
    cache = encode(
        [
            {"n": 2, "split_sha256": sha256(data)},
            {"sample_id": "0", "parsed": 0, "ok": True},
            {"sample_id": "1", "parsed": 0, "ok": True},
        ]
    )
    (reports / "ck.predictions.jsonl").write_bytes(cache)
    for kind in ("report", "predictions", "errors"):
        info = {**request, "action": "document", "kind": kind, "run": "e"}
        meta, _ = call(tmp_path, info)
        chunk, _ = call(
            tmp_path, {**info, **meta, "action": "download", "document": True, "offset": 0}
        )
        rows = list(map(json.loads, base64.b64decode(chunk["base64"]).splitlines()))
        if kind == "report":
            assert rows[0]["report"] == {"n": 2} and "inputs" not in rows[0]
        else:
            assert [r["id"] for r in rows] == (["1"] if kind == "errors" else ["0", "1"])
    for change in ({"kind": "other"}, {"run": "../other"}, {"run": "missing"}):
        call(tmp_path, {**info, **change}, error=True)
