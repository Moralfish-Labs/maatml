"""Protect evaluation evidence and the separation between drafts and test sets."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from test_studio_provider import FINISHED, JOB, call, create, requires_posix
from typer.testing import CliRunner

from maatml.cli import app
from maatml.studio import evaluation
from maatml.studio.common import encode, sha256

FIELDS = {"requestField": "input", "targetField": "label"}
TARGET = {"category": "access", "team": "identity", "priority": "p4"}


@requires_posix
def test_named_sets_and_predictions(tmp_path: Path) -> None:
    (tmp_path / "model.yml").write_text("name: demo")
    (tmp_path / "seed.jsonl").write_text('{"input":"training","label":1}')
    template = {
        **FIELDS,
        "id": "demo",
        "path": str(tmp_path),
        "seed": "seed.jsonl",
        "files": [],
        "settings": {"epochs": 2},
    }
    project = create(tmp_path, template)
    training = {**project, "action": "train", "target": "local", "settings": {"epochs": 2}}
    train, [spec] = call(tmp_path, training, "submit", replies=[{"result": JOB}])
    output = Path(spec["cwd"]) / "output"
    (output / "prepared").mkdir(parents=True)
    (output / "prepared/train.jsonl").write_text('{"request":"training"}')
    (output / "checkpoints/demo").mkdir(parents=True)
    (output / "eval").mkdir()
    (output / "eval/demo.json").write_text('{"metrics":{"rate":0.4}}')
    rows = [{"input": "hello", "label": TARGET}, {"input": "another", "label": TARGET}]
    saved, _ = call(tmp_path, {**project, "action": "saveEvaluation", "name": "test", "rows": rows})
    assert saved["count"] == 2
    run, [_, job] = call(
        tmp_path,
        {
            **project,
            "run": train["id"],
            "action": "evaluate",
            "checkpoint": "demo",
            "evaluationSet": saved["id"],
        },
        "submit",
        replies=[{"result": FINISHED}, {"result": {**JOB, "id": "job2"}}],
    )
    args = job["args"]
    assert "--gate" in args and "--cache" in args and "--no-record-gates" in args
    split = args[args.index("--split") + 1]
    report = Path(spec["cwd"]) / args[args.index("--out") + 1]
    raw = (output / "prepared" / f"{split}.jsonl").read_bytes()
    assert sha256(raw) == saved["id"]
    (report / f"demo.{split}.json").write_text('{"metrics":{"rate":0.5}}')
    cache = [
        {"n": 2, "split_sha256": saved["id"]},
        {"sample_id": "evaluation-1", "parsed": {**TARGET, "summary": "Fine"}, "ok": True},
        {"sample_id": "evaluation-2", "parsed": None, "ok": False},
    ]
    (report / f"demo.{split}.predictions.jsonl").write_bytes(encode(cache))
    view, _ = call(tmp_path, {**project, "action": "open"}, replies=[{"result": FINISHED}] * 2)
    assert view["evaluationSets"] == [saved] and view["version"] == project["version"]
    lookup = {r["id"]: r for r in view["runs"]}
    assert lookup[run["id"]]["hasPredictions"]
    assert lookup[run["id"]]["report"]["metrics"]["rate"] == 0.5
    assert lookup[train["id"]]["report"]["metrics"]["rate"] == 0.4
    request = {**project, "action": "predictions", "run": run["id"]}
    predictions, _ = call(tmp_path, request)
    assert [r["match"] for r in predictions["rows"]] == [True, False]
    assert [r["request"] for r in predictions["rows"]] == ["hello", "another"]
    (output / "prepared" / f"{split}.jsonl").write_bytes(raw + b"\n")
    reason, _ = call(tmp_path, request, error=True)
    assert "no longer matches" in reason


def test_overlap_confirmation_and_integrity(tmp_path: Path) -> None:
    output = tmp_path / "output"
    (output / "prepared").mkdir(parents=True)
    (output / "checkpoints/ck").mkdir(parents=True)
    (output / "prepared/train.jsonl").write_text('{"request":" Existing  Sample "}')
    (tmp_path / "model.yml").write_text("name: demo")
    fields = {**FIELDS, "path": str(tmp_path)}
    sample = {"input": "existing sample", "label": TARGET}
    saved = evaluation.save(tmp_path, fields, {"rows": [sample], "name": "holdout"})
    with pytest.raises(ValueError, match="Duplicate"):
        evaluation.save(tmp_path, fields, {"rows": [sample, sample], "name": "more"})
    with pytest.raises(ValueError, match="new name"):
        evaluation.save(
            tmp_path, fields, {"rows": [{**sample, "input": "other"}], "name": "holdout"}
        )
    run = {"target": "gpu", "id": "example"}
    q = {"evaluationSet": saved["id"], "checkpoint": "ck", "run": "source"}
    with pytest.raises(ValueError, match="Confirm"):
        evaluation.arguments(tmp_path, output, q, run)
    with pytest.raises(ValueError, match="overlaps"):
        evaluation.arguments(tmp_path, output, {**q, "confirmTransfer": True}, run)
    with pytest.raises(ValueError, match="Invalid identifier"):
        evaluation.arguments(tmp_path, output, {**q, "checkpoint": "../escape"}, run)


@pytest.mark.parametrize("separate", [True, False])
def test_cli_isolates_gate_record_only_on_request(tmp_path, monkeypatch, separate):
    (tmp_path / "model.yml").write_text(
        "name: example\nmodel_id: example\narchitecture: causal_sft\nversion: 0.1.0\n"
        "dataset:\n  seed_samples: seed.jsonl\n"
    )
    (tmp_path / "seed.jsonl").write_text("")
    options = {}

    def capture(md, **kwargs):
        options.update(kwargs)
        return SimpleNamespace(passed=True), tmp_path

    monkeypatch.setattr("maatml.evaluation.runner.evaluate_model", capture)
    args = ["evaluate", str(tmp_path), "--gate", "--cache"]
    if separate:
        args.append("--no-record-gates")
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, result.output
    assert options["gate"] and options["cache_predictions"]
    assert options["record_gates"] is not separate


def test_paged_predictions_reject_misaligned_rows(tmp_path):
    run = {"action": "evaluate", "checkpoint": "demo", "split": "test", "id": "trial"}
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    rows = [
        {"sample_id": str(i), "request": f"Question {i}", "expected_output": TARGET}
        for i in range(201)
    ]
    data = encode(rows)
    (prepared / "test.jsonl").write_bytes(data)
    cache = evaluation.cache_file(tmp_path, run)
    cache.parent.mkdir(parents=True)
    records = [{"n": len(rows), "split_sha256": sha256(data)}]
    for row in rows:
        records.append({"sample_id": row["sample_id"], "ok": True, "parsed": TARGET})
    cache.write_bytes(encode(records))
    page = evaluation.predictions(tmp_path, run, {})
    assert page["total"] == 201 and len(page["rows"]) == page["nextOffset"] == 200
    last = evaluation.predictions(tmp_path, run, {"offset": 200})
    assert last["nextOffset"] is None and last["rows"][0]["id"] == "200"
    records[-1]["sample_id"] = "different"
    cache.write_bytes(encode(records))
    with pytest.raises(ValueError, match="sample ID"):
        evaluation.predictions(tmp_path, run, {"offset": 200})
    with pytest.raises(ValueError, match="offset"):
        evaluation.predictions(tmp_path, run, {"offset": -1})


def test_evaluation_labels_check_declared_schema_with_optional_summary(tmp_path):
    (tmp_path / "model.yml").write_text(
        "task: support_ticket_triage\ndataset:\n  schema: target.json\n"
    )
    (tmp_path / "target.json").write_text(
        '{"type":"object","required":["team","category","priority","summary"],'
        '"properties":{"priority":{"enum":["p1","p2","p3","p4"]},'
        '"summary":{"type":"string","minLength":1}}}'
    )
    recipe = {**FIELDS, "files": ["target.json"], "path": str(tmp_path)}
    sample = {"input": "question", "label": TARGET}
    saved = evaluation.save(tmp_path, recipe, {"rows": [sample], "name": "valid"})
    assert saved["count"] == 1
    for target in [{**TARGET, "priority": "p0"}, {**TARGET, "summary": ""}, {"priority": "p2"}]:
        with pytest.raises(ValueError, match="Invalid target at row 1"):
            evaluation.save(
                tmp_path, recipe, {"rows": [{**sample, "label": target}], "name": "bad"}
            )


def test_custom_fields_survive_freeze_and_review(tmp_path):
    (tmp_path / "model.yml").write_text("name: custom")
    recipe = {**FIELDS, "path": str(tmp_path)}
    saved = evaluation.save(
        tmp_path,
        recipe,
        {"name": "novel", "rows": [{"input": "What?", "label": "Yes", "split": "train"}]},
    )
    output = tmp_path / "output"
    (output / "prepared").mkdir(parents=True)
    (output / "prepared/train.jsonl").write_text('{"input":"known"}')
    run = {"id": "trial", "checkpoint": "chosen", "action": "evaluate"}
    split = evaluation._stage(tmp_path, output, saved["id"], run, recipe)
    run["split"] = split
    assert (output / f"prepared/{split}.jsonl").read_bytes() == encode(
        [{"sample_id": "evaluation-1", "input": "What?", "label": "Yes"}]
    )
    cache = evaluation.cache_file(output, run)
    cache.parent.mkdir(parents=True)
    cache.write_bytes(
        encode(
            [
                {"n": 1, "split_sha256": saved["id"]},
                {"sample_id": "evaluation-1", "parsed": "Yes", "ok": True},
            ]
        )
    )
    row = evaluation.predictions(output, run, {})["rows"][0]
    assert row["match"] and row["request"] == "What?" and row["expected"] == "Yes"


def test_media_freeze_overlap_and_review(tmp_path):
    image = pytest.importorskip("PIL.Image")
    (tmp_path / "model.yml").write_text(
        "architecture: vlm_sft\nevaluation:\n  metrics: vision_vlm\n"
    )
    sample = {
        "image": "sample.png",
        "prompt": "Describe this scene",
        "expected_output": {"description": "A red square"},
    }
    recipe = {
        "path": str(tmp_path),
        "files": ["sample.png"],
        "requestField": "image",
        "targetField": "expected_output",
    }
    image.new("RGB", (8, 8), "red").save(tmp_path / "sample.png")
    with pytest.raises(ValueError, match="gt"):
        evaluation.save(tmp_path, recipe, {"name": "novel", "rows": [sample]})
    sample["gt"] = {
        "scene": "plain",
        "shape_counts": {"square": 1},
        "arms": "raised",
        "stance": "wide",
    }
    saved = evaluation.save(tmp_path, recipe, {"name": "novel", "rows": [sample]})
    with pytest.raises(ValueError, match="image|Image"):
        evaluation.save(
            tmp_path, recipe, {"name": "invalid", "rows": [dict(sample, image="../sample.png")]}
        )
    output = tmp_path / "work/output"
    (output / "prepared").mkdir(parents=True)
    (output / "prepared/train.jsonl").write_text('{"image":"train.png"}')
    train = output.parent / "train.png"
    train.write_bytes((tmp_path / "sample.png").read_bytes())
    run = {"id": "trial", "action": "evaluate", "checkpoint": "chosen"}
    with pytest.raises(ValueError, match="overlaps"):
        evaluation._stage(tmp_path, output, saved["id"], run, recipe)
    assert not (output.parent / "sample.png").exists()
    image.new("RGB", (8, 8), "blue").save(train)
    run["split"] = evaluation._stage(tmp_path, output, saved["id"], run, recipe)
    from maatml.studio.common import dataset

    frozen = dataset((output / "prepared" / (run["split"] + ".jsonl")).read_bytes())[0]
    assert frozen["gt"] == sample["gt"]
    assert (output.parent / "sample.png").read_bytes() == (tmp_path / "sample.png").read_bytes()
    cache = evaluation.cache_file(output, run)
    cache.parent.mkdir(parents=True)
    cache.write_bytes(
        encode(
            [
                {"n": 1, "split_sha256": saved["id"]},
                {"sample_id": "evaluation-1", "parsed": sample["expected_output"], "ok": True},
            ]
        )
    )
    row = evaluation.predictions(output, run, {})["rows"][0]
    assert row["match"] and row["image"] == sample["image"] and row["prompt"] == sample["prompt"]
    image.new("RGB", (8, 8), "green").save(tmp_path / "sample.png")
    with pytest.raises(ValueError, match="changed"):
        evaluation._stage(tmp_path, output, saved["id"], run, recipe)


@pytest.mark.parametrize("passed", [True, False])
def test_export_cli_prepared_parity_uses_deployed_files(tmp_path, monkeypatch, passed):
    (tmp_path / "model.yml").write_text(
        "name: example\nmodel_id: example\narchitecture: causal_sft\nversion: 0.1.0\n"
        "dataset:\n  seed_samples: seed.jsonl\n"
    )
    (tmp_path / "seed.jsonl").write_text("")
    (tmp_path / "output/checkpoints/demo").mkdir(parents=True)
    captured = {}

    def fake_export(md, ckpt, out_dir, **kwargs):
        out_dir.mkdir(parents=True)

    def fake_evaluation(md, **options):
        captured.update(options)
        return SimpleNamespace(passed=passed), tmp_path

    monkeypatch.setattr("maatml.export.bundle.export_model", fake_export)
    monkeypatch.setattr("maatml.evaluation.runner.evaluate_model", fake_evaluation)
    result = CliRunner().invoke(
        app, ["export", str(tmp_path), "--checkpoint", "demo", "--parity-prepared"]
    )
    assert result.exit_code == (0 if passed else 1), result.output
    assert captured["checkpoint"] == str(tmp_path / "output/export/demo")
    assert captured["split"] == "test" and captured["gate"] and not captured["record_gates"]
    assert captured["out_dir"] == tmp_path / "output/studio-parity/demo"
