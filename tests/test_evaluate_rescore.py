"""evaluate --rescore: a report rebuilt from a predictions cache, with no predictor or validator."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from maatml.cli import app
from maatml.config import load_model_def
from maatml.evaluation.harness import GateConfigError
from maatml.evaluation.predictions import PredictionsError
from maatml.evaluation.runner import evaluate_model
from maatml.registry import METRICS, PREDICTORS, VALIDATORS
from maatml.runs import RunRecord, _append_record, get_run
from maatml.validation.base import ValidationError, ValidationResult

runner = CliRunner()

_MODEL_YML = """name: rescore-test
model_id: rescore-test
version: 0.1.0
architecture: rescore_test
dataset:
  format: jsonl_seed
  seed_samples: datasets/samples/seed_samples.jsonl
evaluation:
  predictor: rescore_pred
  validator: rescore_validator
  metrics: rescore_metrics
  slices: [language]
  gates:
    output_nonempty_rate: 0.5
training:
  base_model: sshleifer/tiny-gpt2
"""

CALLS = {"predict": 0, "validate": 0}


class Predictor:
    def setup(self, checkpoint_dir, **kwargs):
        pass

    def predict(self, row):
        CALLS["predict"] += 1
        return row["answer"]


def _validate(raw_output, **kwargs):
    CALLS["validate"] += 1
    words = raw_output.split()
    wrong = sum(1 for word in words if word == "bad")
    result = ValidationResult(raw_output=raw_output, passed_layers={1}, n_layers=2)
    if wrong:
        result.errors.append(ValidationError(layer=2, code="bad_word", message="said bad"))
    else:
        result.passed_layers.add(2)
    result.extras["words"] = len(words)
    result.extras["word_errors"] = wrong
    return result


def _metrics(rows):
    words = sum(int(row.result.extras.get("words", 0)) for row in rows)
    errors = sum(int(row.result.extras.get("word_errors", 0)) for row in rows)
    ok = sum(1 for row in rows if row.result.ok)
    return {
        "word_accuracy_rate": (words - errors) / words if words else 0.0,
        "all_layers_pass_rate": ok / len(rows) if rows else 0.0,
        "__counts__": {
            "word_accuracy_rate": [words - errors, words],
            "all_layers_pass_rate": [ok, len(rows)],
        },
    }


@pytest.fixture(autouse=True)
def _registry():
    CALLS.update(predict=0, validate=0)
    PREDICTORS.register("rescore_pred", Predictor, source="test")
    VALIDATORS.register("rescore_validator", _validate, source="test")
    METRICS.register("rescore_metrics", _metrics, source="test")
    yield
    PREDICTORS.unregister("rescore_pred")
    VALIDATORS.unregister("rescore_validator")
    METRICS.unregister("rescore_metrics")


def _rows() -> list[dict]:
    answers = {
        "en": ["one two three", "one bad three", "four five six"],
        "ar": ["seven eight", "bad bad nine", "ten"],
        "fr": ["bad eleven", "twelve thirteen", "bad"],
    }
    return [
        {"sample_id": f"{lang}-{i}", "language": lang, "request": "say it", "answer": answer}
        for lang, said in answers.items()
        for i, answer in enumerate(said)
    ]


def _write_test(mdir: Path, rows: list[dict]) -> None:
    lines = "".join(json.dumps(row) + "\n" for row in rows)
    (mdir / "output" / "prepared" / "test.jsonl").write_text(lines, encoding="utf-8")


def _model_dir(tmp_path: Path) -> Path:
    mdir = tmp_path / "model"
    (mdir / "datasets" / "samples").mkdir(parents=True)
    (mdir / "datasets" / "samples" / "seed_samples.jsonl").write_text("")
    (mdir / "output" / "prepared").mkdir(parents=True)
    _write_test(mdir, _rows())
    (mdir / "model.yml").write_text(_MODEL_YML)
    run = mdir / "output" / "checkpoints" / "run-r"
    run.mkdir(parents=True)
    (run / "schema.json").write_text("{}")
    md = load_model_def(mdir, load_plugins=False)
    _append_record(
        md,
        RunRecord(
            run_id="run-r",
            identity="rescore-test@0.1.0",
            architecture="rescore_test",
            status="completed",
            started_at="2026-01-01T00:00:00Z",
            out_dir=str(run),
        ),
    )
    return mdir


def _evaluated(tmp_path: Path) -> tuple[Path, dict]:
    mdir = _model_dir(tmp_path)
    md = load_model_def(mdir, load_plugins=False)
    _report, path = evaluate_model(md, device="cpu", gate=True, cache_predictions=True)
    assert CALLS == {"predict": 9, "validate": 9}
    return mdir, json.loads(path.read_text())


def _same_evidence(a: dict, b: dict) -> None:
    for key in ("n", "metrics", "counts", "slices", "per_class", "pathologies", "latency_ms"):
        assert a[key] == b[key], key
    assert a["sample_failures"] == b["sample_failures"]
    assert a["extras"]["split_sha256"] == b["extras"]["split_sha256"]
    assert a["gates"]["results"] == b["gates"]["results"]


def test_rescore_on_the_same_split_reproduces_the_report(tmp_path: Path) -> None:
    mdir, original = _evaluated(tmp_path)
    md = load_model_def(mdir, load_plugins=False)
    _report, path = evaluate_model(md, device="cpu", gate=True, rescore="run-r")
    assert CALLS == {"predict": 9, "validate": 9}, "a re-score runs neither"
    rescored = json.loads(path.read_text())
    _same_evidence(rescored, original)
    source = rescored["extras"]["rescored_from"]
    assert source["cache"] == "run-r.predictions.jsonl"
    assert source["split_sha256"] == original["extras"]["split_sha256"]
    assert source["cached_rows"] == source["rows_used"] == 9


def test_rescore_on_a_narrowed_split_counts_only_its_rows(tmp_path: Path) -> None:
    mdir, original = _evaluated(tmp_path)
    kept = [row for row in _rows() if row["language"] != "fr"]
    _write_test(mdir, kept)
    md = load_model_def(mdir, load_plugins=False)
    _report, path = evaluate_model(md, device="cpu", gate=True, rescore="run-r")
    assert CALLS == {"predict": 9, "validate": 9}
    rescored = json.loads(path.read_text())
    assert rescored["n"] == 6
    # en: 9 words, 1 bad; ar: 6 words, 2 bad.  ok rows: en 2, ar 2.
    assert rescored["counts"]["word_accuracy_rate"] == {"k": 12, "n": 15}
    assert rescored["counts"]["all_layers_pass_rate"] == {"k": 4, "n": 6}
    assert set(rescored["slices"]["language"]) == {"en", "ar"}
    for language in ("en", "ar"):
        assert rescored["slices"]["language"][language] == original["slices"]["language"][language]
    assert rescored["extras"]["split_sha256"] != original["extras"]["split_sha256"]
    assert (
        rescored["extras"]["rescored_from"]["split_sha256"] == (original["extras"]["split_sha256"])
    )
    assert rescored["extras"]["rescored_from"]["rows_used"] == 6
    header = json.loads((md.eval_dir / "run-r.predictions.jsonl").read_text().splitlines()[0])
    assert header["n"] == 6 and header["split_sha256"] == rescored["extras"]["split_sha256"]
    record = get_run(md, "run-r")
    assert record is not None
    assert record.gates["benchmark_sha256"] == rescored["extras"]["split_sha256"]
    # The narrowed cache re-scores again to the same report.
    _again, again_path = evaluate_model(md, device="cpu", gate=True, rescore="run-r")
    _same_evidence(json.loads(again_path.read_text()), rescored)


def test_rescore_refuses_a_row_the_cache_never_measured(tmp_path: Path) -> None:
    mdir, _original = _evaluated(tmp_path)
    extra = {"sample_id": "en-9", "language": "en", "request": "say it", "answer": "new"}
    _write_test(mdir, [*_rows(), extra])
    md = load_model_def(mdir, load_plugins=False)
    with pytest.raises(PredictionsError, match="1 of 10 split rows are not in"):
        evaluate_model(md, device="cpu", rescore="run-r")
    assert CALLS == {"predict": 9, "validate": 9}


def test_rescore_refuses_a_row_that_changed_since_it_was_cached(tmp_path: Path) -> None:
    mdir, _original = _evaluated(tmp_path)
    rows = _rows()
    rows[0]["answer"] = "a different gold answer"
    _write_test(mdir, rows)
    md = load_model_def(mdir, load_plugins=False)
    with pytest.raises(PredictionsError, match="en-0.*changed since it was cached.*answer"):
        evaluate_model(md, device="cpu", rescore="run-r")


def test_rescore_needs_a_cache_with_the_whole_verdict(tmp_path: Path) -> None:
    mdir = _model_dir(tmp_path)
    md = load_model_def(mdir, load_plugins=False)
    evaluate_model(md, device="cpu")
    with pytest.raises(GateConfigError, match="no predictions cache"):
        evaluate_model(md, device="cpu", rescore="run-r")

    evaluate_model(md, device="cpu", cache_predictions=True)
    cache = md.eval_dir / "run-r.predictions.jsonl"
    lines = cache.read_text().splitlines()
    rows = [json.loads(line) for line in lines[1:]]
    for row in rows:
        row.pop("extras")
    cache.write_text("\n".join([lines[0], *(json.dumps(row) for row in rows)]) + "\n")
    with pytest.raises(PredictionsError, match="predates kept validator extras"):
        evaluate_model(md, device="cpu", rescore="run-r")


def test_rescore_refuses_a_verdict_that_does_not_follow_from_its_layers(tmp_path: Path) -> None:
    mdir, _original = _evaluated(tmp_path)
    md = load_model_def(mdir, load_plugins=False)
    cache = md.eval_dir / "run-r.predictions.jsonl"
    lines = cache.read_text().splitlines()
    rows = [json.loads(line) for line in lines[1:]]
    failing = next(row for row in rows if not row["ok"])
    failing["ok"] = True
    cache.write_text("\n".join([lines[0], *(json.dumps(row) for row in rows)]) + "\n")
    with pytest.raises(PredictionsError, match="does not follow from its layers"):
        evaluate_model(md, device="cpu", rescore="run-r")


def test_cli_rescore_and_its_refusals(tmp_path: Path) -> None:
    mdir, _original = _evaluated(tmp_path)
    ok = runner.invoke(app, ["evaluate", str(mdir), "--gate", "--rescore", "run-r"])
    assert ok.exit_code == 0, ok.output
    assert CALLS["predict"] == 9
    other = runner.invoke(
        app, ["evaluate", str(mdir), "--rescore", "run-r", "--checkpoint", "run-x"]
    )
    assert other.exit_code != 0
    assert "names another run" in other.output
    _write_test(mdir, [*_rows(), {"sample_id": "x", "language": "en", "answer": "y"}])
    missing = runner.invoke(app, ["evaluate", str(mdir), "--rescore", "run-r"])
    assert missing.exit_code != 0
    assert "not in" in missing.output


def test_rescore_of_a_labelled_report_rebuilds_it_in_place(tmp_path: Path) -> None:
    mdir, original = _evaluated(tmp_path)
    md = load_model_def(mdir, load_plugins=False)
    seed_dir = md.eval_dir / "seed-2"
    _report, seed_path = evaluate_model(md, device="cpu", cache_predictions=True, out_dir=seed_dir)
    assert json.loads(seed_path.read_text())["gates"] is None
    before = get_run(md, "run-r")
    assert before is not None

    _report, path = evaluate_model(md, device="cpu", gate=True, rescore="seed-2/run-r")
    assert CALLS == {"predict": 18, "validate": 18}, "a re-score runs neither"
    assert path == seed_path
    rescored = json.loads(path.read_text())
    assert rescored["gates"]["results"] == original["gates"]["results"]
    assert rescored["extras"]["rescored_from"]["cache"] == "run-r.predictions.jsonl"
    assert json.loads((md.eval_dir / "run-r.json").read_text()) == original
    after = get_run(md, "run-r")
    assert after is not None and after.gates == before.gates


def test_rescore_refuses_a_report_outside_the_eval_folder(tmp_path: Path) -> None:
    mdir, _original = _evaluated(tmp_path)
    md = load_model_def(mdir, load_plugins=False)
    for bad in ("../run-r", "/tmp/run-r"):
        with pytest.raises(GateConfigError, match="a report under output/eval/"):
            evaluate_model(md, device="cpu", rescore=bad)
    with pytest.raises(GateConfigError, match="seed-9/run-r has no predictions cache"):
        evaluate_model(md, device="cpu", rescore="seed-9/run-r")
