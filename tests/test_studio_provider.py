"""Exercise the studio JSON-lines protocol across fresh provider processes."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from maatml.training.checkpoint_snapshot import publish_sft_checkpoint

requires_posix = pytest.mark.skipif(os.name != "posix", reason="Studio requires POSIX file locks")

OWNER = "a" * 64
JOB = {"id": "job-1", "startedAt": 1, "status": "running"}
FINISHED = {**JOB, "status": "succeeded", "exitCode": 0}
GET = {"op": "get", "id": JOB["id"]}


def call(home, request, mode="read", *, transfer=False, replies=(), error=False):
    """Supply one host reply per expected job operation and capture the transcript."""
    envelope = {
        "request": request,
        "mode": mode,
        "owner": OWNER,
        "home": str(home),
        "transfer": transfer,
    }
    proc = subprocess.run(
        [sys.executable, "-m", "maatml.studio"],
        input="".join(json.dumps(msg) + "\n" for msg in (envelope, *replies)),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    messages = [json.loads(line) for line in proc.stdout.splitlines()]
    assert len(messages) == len(replies) + 1, messages
    result = messages.pop()
    assert result["op"] == ("error" if error else "done"), result
    return result["error" if error else "result"], messages


def create(home, template, targets=()):
    config = {"templates": [template], "targets": targets}
    (home / "maatml.json").write_text(json.dumps(config))
    created, _ = call(home, {"action": "create", "name": "Test", "template": template["id"]})
    project = created["id"]
    draft, _ = call(home, {"action": "open", "project": project})
    return {"project": project, "version": draft["version"], "requestId": "one"}


@pytest.fixture
def training(tmp_path):
    (tmp_path / "cluster").mkdir()
    (tmp_path / "model.yml").write_text("name: demo")
    (tmp_path / "seed.jsonl").write_text('{"a":"before","b":1}')
    template = {
        "id": "demo",
        "name": "Demo",
        "path": str(tmp_path),
        "seed": "seed.jsonl",
        "files": [],
        "requestField": "a",
        "targetField": "b",
        "settings": {"epochs": 2},
    }
    gpu = {"id": "gpu", "name": "GPU", "partition": "train", "root": str(tmp_path / "cluster")}
    return {
        **create(tmp_path, template, [gpu]),
        "action": "train",
        "target": "local",
        "settings": {"epochs": 2},
    }


@pytest.mark.parametrize(
    "action",
    ["train", "prepare", "export", "serve", "resume", "evaluate", "stop", "cancelTraining"],
)
def test_authorization_precedes_staging(tmp_path, action):
    reason, _ = call(tmp_path, {"action": action}, error=True)
    assert "authorization" in reason
    assert not (tmp_path / "maatml").exists()


@pytest.mark.skipif(os.name == "posix", reason="Studio is supported on POSIX")
def test_unsupported_host_refuses_before_creating_storage(tmp_path):
    (tmp_path / "maatml.json").write_text('{"templates":[]}')
    reason, ops = call(tmp_path, {"action": "list"}, error=True)
    assert "POSIX file locks" in reason
    assert not ops and not (tmp_path / "maatml").exists()


@requires_posix
def test_job_control_stays_with_host(tmp_path):
    project = tmp_path / "maatml" / OWNER / "projects/example"
    server = project / "runs/server"
    server.mkdir(parents=True)
    (tmp_path / "maatml.json").write_text('{"templates":[]}')
    (project / "meta.json").write_text("{}")
    (server / "meta.json").write_text('{"action":"serve","job":"job-1"}')
    stop = {"action": "stop", "run": "server", "project": "example"}
    cancel = [{"op": "cancel", "id": "job-1"}]
    assert call(tmp_path, stop, "cancel", replies=[{"error": "denied"}], error=True) == (
        "denied",
        cancel,
    )
    assert call(tmp_path, stop, "cancel", replies=[{"result": None}]) == ({"id": "server"}, cancel)


@requires_posix
def test_invalid_paths_and_overrides(tmp_path, training):
    reason, _ = call(tmp_path, {"action": "open", "project": "../../account"}, error=True)
    assert "identifier" in reason
    for epochs in [-1, 1.5, "4 --force", True]:
        reason, _ = call(
            tmp_path, {**training, "settings": {"epochs": epochs}}, "submit", error=True
        )
        assert "epochs" in reason
    assert not (tmp_path / "maatml" / OWNER / "work").exists()


@requires_posix
def test_snapshots_transfers_reconnect_and_download(tmp_path, training):
    remote = tmp_path / "cluster"
    req = {**training, "target": "gpu"}
    preview = {**req, "action": "preview"}
    call(tmp_path, preview, error=True)
    plan, _ = call(tmp_path, preview, transfer=True)
    assert plan["matched"] == 0
    call(tmp_path, req, "submit", transfer=True, error=True)
    assert not (remote / OWNER).exists()
    req["token"] = plan["token"]
    run, [spec] = call(tmp_path, req, "submit", transfer=True, replies=[{"result": JOB}])
    assert call(tmp_path, req, "submit", transfer=True) == (run, [])
    assert spec["op"] == "submit"
    assert spec["bin"] == "srun"
    assert spec["args"][:4] == ["--partition=train", "--ntasks=1", "maatml", "run"]
    work = Path(spec["cwd"])
    assert work.is_relative_to(remote / OWNER / "work")
    output = work / "output"
    (output / "eval").mkdir(parents=True)
    (output / "export").mkdir()
    report = output / "eval/report.json"
    report.write_text('{"metrics":{"accuracy":0.97}}')
    weights = output / "export/weights"
    weights.write_bytes(b"abc")

    project = req["project"]
    save = {
        "action": "save",
        "project": project,
        "version": req["version"],
        "rows": [{"a": "after", "b": 2}],
    }
    new, _ = call(tmp_path, save)
    call(tmp_path, save, error=True)
    assert "before" in (work / "seed.jsonl").read_text()
    req.update(version=new["version"], requestId="two")
    call(tmp_path, req, "submit", transfer=True, error=True)
    changed, _ = call(tmp_path, {**req, "action": "preview"}, transfer=True)
    assert changed["files"] == ["seed.jsonl"]

    reopen = {"action": "open", "project": project}
    result, ops = call(tmp_path, reopen, transfer=True, replies=[{"result": FINISHED}])
    assert ops == [GET]
    assert result["runs"][0]["report"]["metrics"]["accuracy"] == 0.97
    download = {
        "action": "download",
        "project": project,
        "run": run["id"],
        "name": "export/weights",
        "offset": 0,
    }
    call(tmp_path, download, error=True)
    chunk, _ = call(tmp_path, download, transfer=True)
    assert chunk == {"base64": "YWJj", "eof": True}
    (output / "export/alias").symlink_to(work / "model.yml")
    for name in ["../model.yml", "/etc/profile", "export/../model.yml", "export/alias"]:
        call(tmp_path, {**download, "name": name}, transfer=True, error=True)
    report.write_text('{"metrics":{"accuracy":0.45}}')
    cached, _ = call(tmp_path, reopen, transfer=True)
    assert cached["runs"][0]["report"]["metrics"]["accuracy"] == 0.97
    remote.rename(tmp_path / "offline")
    offline, _ = call(tmp_path, reopen, transfer=True)
    assert offline["runs"][0]["report"]["metrics"]["accuracy"] == 0.97


@requires_posix
def test_resume_verifies_optimizer_state(tmp_path, training):
    run, [spec] = call(tmp_path, training, "submit", replies=[{"result": JOB}])
    checkpoint = Path(spec["cwd"]) / "output/checkpoints/train/checkpoint-20"
    checkpoint.mkdir(parents=True)
    for name in ["optimizer.pt", "scheduler.pt", "rng_state.pth", "model.safetensors"]:
        (checkpoint / name).write_bytes(name.encode())
    (checkpoint / "trainer_state.json").write_text('{"global_step":20}')
    (checkpoint / "config.json").write_text("{}")
    publish_sft_checkpoint(checkpoint, 20, "a" * 64)

    resume = {"action": "resume", "project": training["project"], "run": run["id"]}
    interrupted = {"result": {**JOB, "status": "interrupted"}}
    _, [get, restart] = call(
        tmp_path, resume, "submit", replies=[interrupted, {"result": {**JOB, "id": "job-2"}}]
    )
    assert get == GET
    assert restart["op"] == "submit"
    args = restart["args"]
    assert args[args.index("--resume") + 1] == str(checkpoint)
    (checkpoint / "optimizer.pt").write_text("changed")
    reason, ops = call(tmp_path, resume, "submit", replies=[interrupted], error=True)
    assert ops == [GET]
    assert "checkpoint" in reason.lower()


@requires_posix
def test_prepare_real_recipe(tmp_path):
    example = Path(__file__).resolve().parents[1] / "examples/support-ticket-triage"
    template = {
        "id": "tickets",
        "name": "Ticket smoke",
        "path": str(example),
        "seed": "datasets/samples/seed_samples.jsonl",
        "requestField": "request",
        "targetField": "expected_output",
        "settings": {},
        "files": [
            "datasets/schema.json",
            "datasets/prompt_spec.json",
            "datasets/samples/test_prompt_set.jsonl",
            "triage_plugin/__init__.py",
            "triage_plugin/constants.py",
            "triage_plugin/metrics.py",
            "triage_plugin/validator.py",
        ],
    }
    req = {**create(tmp_path, template), "action": "prepare"}
    run, [spec] = call(tmp_path, req, "submit", replies=[{"result": JOB}])
    assert spec["op"] == "submit"
    assert spec["bin"] == "maatml"
    assert spec["args"] == ["prepare", "."]
    assert spec["resumeKey"] == spec["lockKey"]
    assert "inheritEnv" not in spec
    cwd = Path(spec["cwd"])
    assert cwd.resolve().is_relative_to((tmp_path / "maatml" / OWNER / "work").resolve())
    proc = subprocess.run(
        [sys.executable, "-m", "maatml.cli", *spec["args"]],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr
    assert (cwd / "output/prepared/train.jsonl").stat().st_size > 0
    result, ops = call(
        tmp_path, {"action": "open", "project": req["project"]}, replies=[{"result": FINISHED}]
    )
    assert ops == [GET]
    saved = result["runs"][0]
    assert saved["id"] == run["id"]
    assert saved["status"] == "succeeded"


@requires_posix
def test_owner_storage_cannot_redirect_to_another_account(tmp_path):
    (tmp_path / "maatml.json").write_text('{"templates":[]}')
    storage = tmp_path / "maatml"
    other = storage / ("b" * 64)
    other.mkdir(parents=True)
    (storage / OWNER).symlink_to(other, target_is_directory=True)
    reason, ops = call(tmp_path, {"action": "list"}, error=True)
    assert "storage" in reason
    assert not ops and not list(other.iterdir())


@pytest.mark.parametrize("action", ["evaluate", "export", "serve"])
@requires_posix
def test_followup_reuses_frozen_inputs_and_rejects_changes(tmp_path, training, action):
    run, [spec] = call(tmp_path, training, "submit", replies=[{"result": JOB}])
    work = Path(spec["cwd"])
    (work / "output").mkdir()
    request = {"action": action, "run": run["id"], "project": training["project"]}
    if action in ("evaluate", "export"):
        request["checkpoint"] = "ck1"
        (work / "output/checkpoints/ck1").mkdir(parents=True)
        (work / "output/eval").mkdir()
        gate = {"passed": True, "tier": "blocking"}
        gates = {"passed": True, "smoke": False, "results": {"metric": gate}}
        (work / "output/eval/ck1.json").write_text(json.dumps({"passed": True, "gates": gates}))
    result, [get, job] = call(
        tmp_path,
        request,
        "submit",
        replies=[{"result": FINISHED}, {"result": {**JOB, "id": "job-2"}}],
    )
    assert get == GET
    assert job["bin"] == "maatml"
    expected = [action, "."]
    if action in ("evaluate", "export"):
        expected.extend(["--checkpoint", "ck1"])
    if action == "evaluate":
        expected.extend(
            [
                "--split",
                "test",
                "--gate",
                "--cache",
                "--no-record-gates",
                "--out",
                f"./output/studio-evaluations/{result['id']}",
            ]
        )
    assert job["args"] == expected
    assert job["cwd"] == spec["cwd"] and job["lockKey"] == spec["lockKey"]
    (work / "model.yml").write_text("name: changed")
    reason, ops = call(tmp_path, request, "submit", replies=[{"result": FINISHED}], error=True)
    assert ops == [GET] and "inputs changed" in reason
