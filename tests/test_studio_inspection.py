"""Studio inspections operate on authorized snapshots without changing them."""

import json
from pathlib import Path

import pytest
from test_studio_provider import JOB, call, create, requires_posix

from maatml.studio import staging
from maatml.studio.common import encode


@requires_posix
def test_recipe_review_and_snapshot(tmp_path: Path) -> None:
    (tmp_path / "model.yml").write_text(
        "base_model: ./qwen3\ntraining: {grad_accum: 2, precision: bf16}\n"
        "dataset: {schema: schema.json, group_by: family}\n"
        "evaluation: {gates: {accuracy: 0.9}}"
    )
    (tmp_path / "schema.json").write_text('{"type":"object","required":["team"]}')
    seed = [{"text": "Help", "label": {"team": "support"}}]
    (tmp_path / "seed.jsonl").write_bytes(encode(seed))
    template = {
        "id": "approved",
        "name": "Demo",
        "path": str(tmp_path),
        "files": ["schema.json"],
        "seed": "seed.jsonl",
        "settings": {"epochs": 2},
        "requestField": "text",
        "targetField": "label",
    }
    project = create(tmp_path, template)
    info, _ = call(tmp_path, {"action": "recipe", "template": "approved"})
    assert info["model"] == "qwen3" and info["advanced"] == {"gradAccum": 2}
    assert info["gates"] == {"accuracy": 0.9}
    assert str(tmp_path) not in json.dumps(info)
    inspect = {**project, "action": "inspect"}
    review, _ = call(
        tmp_path,
        {
            **inspect,
            "rows": seed + [{"text": " help ", "label": {}}, {"text": "different", "label": {}}],
        },
    )
    assert review["issueCount"] == 2
    assert "Duplicate" in review["issues"][0]["reason"]
    assert "team" in review["issues"][1]["reason"]
    result, ops = call(
        tmp_path, {**project, "action": "prepare"}, "submit", replies=[{"result": JOB}]
    )
    work = Path(ops[0]["cwd"])
    prepared = work / "output/prepared"
    prepared.mkdir(parents=True)
    (prepared / "train.jsonl").write_bytes(encode(seed))
    inspect["run"] = result["id"]
    info, _ = call(tmp_path, inspect)
    assert info["count"] == 1 and info["splits"][0]["count"] == 1
    assert call(tmp_path, {**inspect, "includeRows": True})[0]["rows"] == seed
    altered = work / "seed.jsonl"
    altered.write_bytes(b"")
    assert "no longer matches" in call(tmp_path, inspect, error=True)[0]
    new, _ = call(
        tmp_path, {"action": "create", "name": "Blank", "template": "approved", "empty": True}
    )
    assert call(tmp_path, {"action": "open", "project": new["id"]})[0]["rows"] == []


def test_training_override_bounds() -> None:
    assert "training.grad_accum=3" in staging.arguments("train", {"gradAccum": 3})
    for value in (0, -1, True, 3.2, 999999999):
        with pytest.raises(ValueError):
            staging.arguments("train", {"saveSteps": value})


@requires_posix
def test_training_cancel_requires_matching_mode(tmp_path: Path) -> None:
    (tmp_path / "maatml.json").write_text('{"templates":[]}')
    run = tmp_path / "maatml" / ("a" * 64) / "projects/example/runs/train1"
    run.mkdir(parents=True)
    (run.parent.parent / "meta.json").write_text("{}")
    (run / "meta.json").write_text('{"job":"train1","action":"train"}')
    req = {"project": "example", "run": "train1", "action": "cancelTraining"}
    assert "authorization" in call(tmp_path, req, error=True)[0]
    _, ops = call(tmp_path, req, "cancel", replies=[{"result": None}])
    assert ops == [{"op": "cancel", "id": "train1"}]
