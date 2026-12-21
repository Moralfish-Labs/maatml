"""Exports use an explicit checked checkpoint and preserve verified TAR contents."""

import base64
import io
import json
import os
import tarfile
from hashlib import sha256

import pytest

from maatml.studio import exports


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "export/run-1"
    (root / "nested").mkdir(parents=True)
    data = b"weights" * 800
    (root / "nested/weights").write_bytes(data)
    manifest = {
        "run_id": "run-1",
        "gate_evidence": {
            "run_id": "run-1",
            "gated": True,
            "passed": True,
            "smoke_gated": False,
        },
        "files": [{"path": "nested/weights", "sha256": sha256(data).hexdigest()}],
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


@pytest.mark.skipif(
    not hasattr(os, "O_NOFOLLOW"), reason="Secure download requires no-follow opens"
)
def test_bundle_ranges_preserve_manifest_and_weights(tmp_path, bundle, monkeypatch):
    monkeypatch.setattr(exports, "_CHUNK", 713)
    q = {"checkpoint": "run-1"}
    result = exports.verify_export(tmp_path, q)
    assert result["verified"] and result["files"] == 1
    assert result["bytes"] == 5600
    data = bytearray()
    while len(data) < result["total"]:
        chunk = exports.bundle_chunk(tmp_path, dict(q, version=result["version"], offset=len(data)))
        part = base64.b64decode(chunk["base64"], validate=True)
        assert 0 < len(part) <= 713
        data.extend(part)
        assert result["total"] == chunk["total"]
        assert chunk["eof"] is (len(data) == result["total"])
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        assert archive.getnames() == ["manifest.json", "nested/weights"]
        for file in archive.getnames():
            assert archive.extractfile(file).read() == (bundle / file).read_bytes()


def test_refuse_download_without_no_follow(tmp_path, bundle, monkeypatch):
    q = {"checkpoint": "run-1"}
    version = exports.verify_export(tmp_path, q)["version"]
    monkeypatch.delattr(os, "O_NOFOLLOW", raising=False)
    with pytest.raises(ValueError, match="no-follow"):
        exports.bundle_chunk(tmp_path, dict(q, version=version, offset=0))


def test_refuse_mutation_after_verification(tmp_path, bundle):
    q = {"checkpoint": "run-1"}
    version = exports.verify_export(tmp_path, q)["version"]
    for offset in (-1, 2**42, False, "0"):
        with pytest.raises(ValueError, match="offset"):
            exports.bundle_chunk(tmp_path, dict(q, version=version, offset=offset))
    (bundle / "nested/weights").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        exports.bundle_chunk(tmp_path, dict(q, version=version, offset=0))
    with pytest.raises(ValueError, match="checksum mismatch"):
        exports.verify_export(tmp_path, q)


@pytest.mark.parametrize(
    "name", ["../outside", "/absolute", "a/../outside", "manifest.json", "C:x"]
)
def test_verify_rejects_unsafe_paths(tmp_path, bundle, name):
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"][0]["path"] = name
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Invalid export file path"):
        exports.verify_export(tmp_path, {"checkpoint": "run-1"})


def test_refuse_unlisted_files_and_links(tmp_path, bundle):
    extra = bundle / "extra"
    extra.write_text("extra")
    with pytest.raises(ValueError, match="unlisted"):
        exports.verify_export(tmp_path, {"checkpoint": "run-1"})
    (bundle / "alias").symlink_to(tmp_path)
    with pytest.raises(ValueError, match="linked"):
        exports.verify_export(tmp_path, {"checkpoint": "run-1"})


@pytest.mark.parametrize(
    "change", [{"passed": False}, {"gated": False}, {"smoke_gated": True}, {"run_id": "other"}]
)
def test_verify_requires_production_evidence(tmp_path, bundle, change):
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["gate_evidence"].update(change)
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="gate evidence"):
        exports.verify_export(tmp_path, {"checkpoint": "run-1"})


def test_export_requires_passing_gates(tmp_path):
    (tmp_path / "checkpoints/run-1").mkdir(parents=True)
    (tmp_path / "eval").mkdir()
    q = {"checkpoint": "run-1"}
    gate = {"tier": "blocking", "passed": True}
    gates = {"passed": True, "smoke": False, "results": {"accuracy": gate}}
    path = tmp_path / "eval/run-1.json"
    path.write_text(json.dumps({"passed": True, "gates": gates}))
    assert exports.export_arguments(tmp_path, q) == ["export", ".", "--checkpoint", "run-1"]
    explicit = exports.export_arguments(tmp_path, dict(q, format="safetensors", parity=False))
    assert explicit == ["export", ".", "--checkpoint", "run-1", "--format", "safetensors"]
    for bad in (None, "mlx", "adapter", "--out", ["safetensors"]):
        with pytest.raises(ValueError, match="safetensors"):
            exports.export_arguments(tmp_path, dict(q, format=bad))
    for parity in (True, "false", 1, None):
        with pytest.raises(ValueError, match="parity"):
            exports.export_arguments(tmp_path, dict(q, parity=parity))
    for change in ({"smoke": True}, {"results": {}}, {"passed": False}):
        path.write_text(json.dumps({"passed": True, "gates": {**gates, **change}}))
        with pytest.raises(ValueError, match="production"):
            exports.export_arguments(tmp_path, q)


def test_export_never_overwrites_existing_bundle(tmp_path, bundle):
    (tmp_path / "checkpoints/run-1").mkdir(parents=True)
    original = (bundle / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="already exists"):
        exports.export_arguments(tmp_path, {"checkpoint": "run-1", "format": "safetensors"})
    assert (bundle / "manifest.json").read_bytes() == original


def test_onnx_requires_frozen_export_parity(tmp_path, bundle):
    report_path = tmp_path / "studio-parity/run-1/run-1.json"
    report_path.parent.mkdir(parents=True)
    (tmp_path / "prepared").mkdir()
    (tmp_path / "prepared/test.jsonl").write_bytes(b"test")
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["architecture"] = "vision_multitask"
    for name in ("config.json", "model.onnx"):
        (bundle / name).write_bytes(b"asset")
        manifest["files"].append({"path": name, "sha256": sha256(b"asset").hexdigest()})
    path.write_text(json.dumps(manifest))
    gates = {
        "passed": True,
        "smoke": False,
        "benchmark_sha256": sha256(b"test").hexdigest(),
        "results": {"quality": {"tier": "blocking", "passed": True}},
    }
    report_path.write_text(json.dumps({"passed": True, "gates": gates}))
    assert (
        exports.verify_export(tmp_path, {"checkpoint": "run-1"})["gateEvidence"]["parity"] == gates
    )
    for changes in (
        {"smoke": True},
        {"passed": False},
        {"results": {}},
        {"benchmark_sha256": "stale"},
    ):
        report_path.write_text(json.dumps({"passed": True, "gates": {**gates, **changes}}))
        with pytest.raises(ValueError, match="parity"):
            exports.verify_export(tmp_path, {"checkpoint": "run-1"})


def test_onnx_recipe_selects_prepared_parity(tmp_path):
    output = tmp_path / "output"
    (tmp_path / "model.yml").write_text("architecture: vision_multitask")
    (output / "checkpoints/ck").mkdir(parents=True)
    (output / "eval").mkdir()
    gates = {
        "passed": True,
        "smoke": False,
        "results": {"quality": {"tier": "blocking", "passed": True}},
    }
    (output / "eval/ck.json").write_text(json.dumps({"passed": True, "gates": gates}))
    q = {"checkpoint": "ck", "format": "onnx", "parity": True}
    assert exports.export_arguments(output, q)[-3:] == ["--format", "onnx", "--parity-prepared"]
    with pytest.raises(ValueError, match="parity"):
        exports.export_arguments(output, dict(q, parity=False))
    with pytest.raises(ValueError, match="onnx"):
        exports.export_arguments(output, dict(q, format="safetensors"))


def test_vlm_missing_processor_rejected(tmp_path, bundle):
    path = bundle / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["architecture"] = "vlm_sft"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="processor"):
        exports.verify_export(tmp_path, {"checkpoint": "run-1"})


def test_infer_stages_private_input_and_returns_verified_output(tmp_path, bundle, monkeypatch):
    from types import SimpleNamespace

    from maatml.registry import PREDICTORS
    from maatml.studio import inference, runs

    class Predictor:
        def setup(self, path, **options):
            assert path == bundle

        def predict(self, row):
            assert row == {"question": "private example"}
            return "answer"

    monkeypatch.setattr(type(PREDICTORS), "require", lambda self, name: Predictor)
    monkeypatch.setattr("maatml.device.resolve_device", lambda _: "cpu")
    root = tmp_path / "model"
    root.mkdir()
    output = root / "output"
    (output / "export").mkdir(parents=True)
    from shutil import copytree

    bundle = copytree(bundle, output / "export/run-1")
    source = {"target": "local", "action": "export", "checkpoint": "run-1"}
    run = {"id": "job", "action": "infer", "status": "succeeded"}
    recipe = {"requestField": "question"}
    q = {"checkpoint": "run-1", "run": "source", "input": "private example"}
    for bad in (
        dict(source, target="gpu"),
        dict(source, action="train"),
        dict(source, checkpoint="other"),
    ):
        with pytest.raises(ValueError, match="matching local"):
            inference.arguments(tmp_path, output, q, bad, run, recipe)
    args = inference.arguments(tmp_path, output, q, source, run, recipe)
    assert run["sourceRun"] == "source" and args[0] == "infer" and q["input"] not in args
    md = SimpleNamespace(
        model_dir=root,
        evaluation={"predictor": "fake"},
        packaging=SimpleNamespace(max_input_tokens=256),
    )
    with pytest.raises(ValueError, match="changed"):
        inference.predict(md, "run-1", "job", "bad")
    inference.predict(md, "run-1", "job", args[-1])
    runs._update_outputs(root, run)
    assert run["inference"] == {"input": q["input"], "output": "answer"}
    (bundle / "nested/weights").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        inference.predict(md, "run-1", "job", args[-1])
