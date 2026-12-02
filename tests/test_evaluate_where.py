"""evaluate --where: only matching rows are read, the report names and hashes them."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from maatml.cli import app
from maatml.config import load_model_def
from maatml.evaluation.harness import GateConfigError, parse_where, select_rows
from maatml.evaluation.runner import evaluate_model
from maatml.registry import PREDICTORS
from maatml.runs import RunRecord, _append_record

runner = CliRunner()

_MODEL_YML = """name: where-test
model_id: where-test
version: 0.1.0
architecture: where_test
dataset:
  format: jsonl_seed
  seed_samples: datasets/samples/seed_samples.jsonl
evaluation:
  predictor: where_pred
  gates:
    output_nonempty_rate: 0.5
training:
  base_model: sshleifer/tiny-gpt2
"""

SEEN: list[str] = []


class EchoPredictor:
    def setup(self, checkpoint_dir, **kwargs):
        pass

    def predict(self, row):
        SEEN.append(row["sample_id"])
        return json.dumps({"id": row["sample_id"]})


@pytest.fixture(autouse=True)
def _registry():
    SEEN.clear()
    PREDICTORS.register("where_pred", EchoPredictor, source="test")
    yield
    PREDICTORS.unregister("where_pred")


def _rows() -> list[dict]:
    views = ["request_free", "goal_present", "request_free", "policy_only", "request_free"]
    return [
        {"sample_id": f"v{i}", "view": view, "flag": i % 2 == 0, "request": "ask", "expected": "ok"}
        for i, view in enumerate(views)
    ]


def _model_dir(tmp_path: Path) -> Path:
    mdir = tmp_path / "model"
    (mdir / "datasets" / "samples").mkdir(parents=True)
    (mdir / "datasets" / "samples" / "seed_samples.jsonl").write_text("")
    prepared = mdir / "output" / "prepared"
    prepared.mkdir(parents=True)
    lines = "".join(json.dumps(row) + "\n" for row in _rows())
    (prepared / "val.jsonl").write_text(lines)
    (prepared / "test.jsonl").write_text(lines)
    (mdir / "model.yml").write_text(_MODEL_YML)
    run = mdir / "output" / "checkpoints" / "run-w"
    run.mkdir(parents=True)
    md = load_model_def(mdir, load_plugins=False)
    _append_record(
        md,
        RunRecord(
            run_id="run-w",
            identity="where-test@0.1.0",
            architecture="where_test",
            status="completed",
            started_at="2026-01-01T00:00:00Z",
            out_dir=str(run),
        ),
    )
    return mdir


def test_where_reads_only_matching_rows_and_hashes_them(tmp_path: Path) -> None:
    mdir = _model_dir(tmp_path)
    md = load_model_def(mdir, load_plugins=False)
    report, path = evaluate_model(
        md, split="val", device="cpu", where={"view": "request_free"}, cache_predictions=True
    )
    assert SEEN == ["v0", "v2", "v4"]
    assert path.name == "run-w.val.view-request_free.json"
    val = mdir / "output" / "prepared" / "val.jsonl"
    # The selected lines' bytes as written: on Windows write_text ends them in \r\n.
    kept = b"".join(
        line for line in val.read_bytes().splitlines(keepends=True) if b"request_free" in line
    )
    assert report.extras["split_sha256"] == hashlib.sha256(kept).hexdigest()
    assert report.extras["split_file_sha256"] == hashlib.sha256(val.read_bytes()).hexdigest()
    assert report.extras["where"] == {"view": "request_free"}
    assert report.extras["rows_in_split"] == 5
    header = json.loads(
        path.with_name("run-w.val.view-request_free.predictions.jsonl").read_text().splitlines()[0]
    )
    assert header["where"] == {"view": "request_free"}
    assert header["split_sha256"] == report.extras["split_sha256"]


def test_whole_split_report_is_unchanged_and_not_overwritten(tmp_path: Path) -> None:
    mdir = _model_dir(tmp_path)
    md = load_model_def(mdir, load_plugins=False)
    whole, whole_path = evaluate_model(md, split="val", device="cpu")
    evaluate_model(md, split="val", device="cpu", where={"view": "request_free"})
    assert whole_path.name == "run-w.val.json" and whole_path.is_file()
    assert "where" not in whole.extras and "split_file_sha256" not in whole.extras
    val = mdir / "output" / "prepared" / "val.jsonl"
    assert whole.extras["split_sha256"] == hashlib.sha256(val.read_bytes()).hexdigest()


def test_cli_gate_with_where(tmp_path: Path) -> None:
    mdir = _model_dir(tmp_path)
    result = runner.invoke(
        app,
        [
            "evaluate",
            str(mdir),
            "--split",
            "val",
            "--gate",
            "--device",
            "cpu",
            "--where",
            "view=request_free",
        ],
    )
    assert result.exit_code == 0, result.output
    report = json.loads((mdir / "output" / "eval" / "run-w.val.view-request_free.json").read_text())
    assert report["n"] == 3 and report["passed"] is True


def test_where_is_refused_on_test_and_blind_and_when_nothing_matches(tmp_path: Path) -> None:
    md = load_model_def(_model_dir(tmp_path), load_plugins=False)
    with pytest.raises(GateConfigError, match="test split is read whole"):
        evaluate_model(md, split="test", device="cpu", where={"view": "request_free"})
    with pytest.raises(GateConfigError, match="blind"):
        evaluate_model(md, split="val", device="cpu", blind=True, where={"view": "request_free"})
    with pytest.raises(ValueError, match="match view=missing"):
        evaluate_model(md, split="val", device="cpu", where={"view": "missing"})
    assert SEEN == []


def test_where_compares_non_strings_as_json_and_needs_every_pair(tmp_path: Path) -> None:
    val = tmp_path / "val.jsonl"
    val.write_text("".join(json.dumps(row) + "\n" for row in _rows()))
    rows, *_ = select_rows(val, {"flag": "true", "view": "request_free"})
    assert [r["sample_id"] for r in rows] == ["v0", "v2", "v4"]
    rows, *_ = select_rows(val, {"flag": "false"})
    assert [r["sample_id"] for r in rows] == ["v1", "v3"]
    rows, *_ = select_rows(val, {"absent": ""})
    assert rows == []


def test_parse_where_refuses_malformed_and_repeated_fields() -> None:
    assert parse_where(["view=request_free", "family=a=b"]) == {
        "view": "request_free",
        "family": "a=b",
    }
    with pytest.raises(ValueError, match="FIELD=VALUE"):
        parse_where(["view"])
    with pytest.raises(ValueError, match="twice"):
        parse_where(["view=a", "view=b"])
    result = runner.invoke(app, ["evaluate", ".", "--where", "=x"])
    assert result.exit_code != 0 and "FIELD=VALUE" in result.output
