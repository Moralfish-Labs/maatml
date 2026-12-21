"""Media workflows use the same provider port and storage layout as the app."""

import base64
import io
from pathlib import Path

import pytest
from test_studio_provider import JOB, OWNER, call, create, requires_posix

from maatml.studio import media, staging


def test_multitask_geometry() -> None:
    heads = {"shape_labels": ["circle"], "scene_labels": ["plain"], "keypoint_names": ["head"]}
    target = {
        "scene": {"label": "plain"},
        "detections": [{"label": "circle", "box": [0, 0, 1, 1]}],
        "pose": {"keypoints": [{"name": "head", "x": 0.4, "y": 0.4}]},
    }
    media.validate_annotation(target, heads)
    for field, value in [
        ("scene", {"label": "unknown"}),
        ("detections", [{"label": "circle", "box": [0, 0, -0.1, 1]}]),
        ("detections", [{"label": "circle", "box": [1, 0, 0, 1]}]),
        ("pose", {"keypoints": [{"name": "head", "x": 1.1, "y": 0}]}),
        ("pose", {"keypoints": [{"name": "unknown", "x": 0.5, "y": 0.25}]}),
    ]:
        with pytest.raises(ValueError):
            media.validate_annotation({**target, field: value}, heads)
    assert "training.image_longest_edge=384" in staging.arguments(
        "train", {"imageLongestEdge": 384}
    )
    with pytest.raises(ValueError, match="imageSize"):
        staging.arguments("train", {"imageSize": 1.5})


@requires_posix
def test_upload_review_and_incremental_remote_snapshot(tmp_path: Path) -> None:
    image = pytest.importorskip("PIL.Image")
    (tmp_path / "model.yml").write_text(
        "architecture: vlm_sft\n"
        "training: {image_longest_edge: 384, user_prompt: Describe}\n"
        "dataset: {group_by: family}\n"
    )
    (tmp_path / "seed.jsonl").write_text("")
    remote = tmp_path / "cluster"
    remote.mkdir()
    template = {
        "id": "vlm",
        "name": "Vision language",
        "path": str(tmp_path),
        "files": [],
        "seed": "seed.jsonl",
        "requestField": "image",
        "targetField": "expected_output",
        "settings": {"epochs": 2},
    }
    req = create(
        tmp_path,
        template,
        [{"id": "gpu", "name": "GPU", "partition": "train", "root": str(remote)}],
    )
    listing, _ = call(tmp_path, {"action": "list"})
    assert listing["studioProtocol"] == 3
    assert listing["templates"][0]["modality"] == "vision-language"
    draft, _ = call(tmp_path, {**req, "action": "open"})
    assert draft["imageField"] == "image" and draft["prompt"] == "Describe"
    info, _ = call(tmp_path, {"action": "recipe", "template": "vlm"})
    assert info["advanced"]["imageLongestEdge"] == 384
    buf = io.BytesIO()
    image.new("RGB", (800, 400), color="blue").save(buf, format="PNG")
    upload = {**req, "action": "uploadMedia", "base64": base64.b64encode(buf.getvalue()).decode()}
    asset, _ = call(tmp_path, upload)
    assert call(tmp_path, upload)[0] == asset
    assert asset["width"] == 800
    preview = {**req, "action": "previewMedia", "path": asset["path"]}
    thumb, _ = call(tmp_path, preview)
    with image.open(io.BytesIO(base64.b64decode(thumb["base64"]))) as decoded:
        assert decoded.size == (768, 384)
    for path in [
        "../secret.png",
        "model.yml",
        "/tmp/test.png",
        "datasets/studio-media/../model.yml",
    ]:
        call(tmp_path, {**preview, "path": path}, error=True)
    call(tmp_path, {**upload, "base64": "YWJj"}, error=True)
    row = {"family": "one", "image": asset["path"], "expected_output": {"description": "blue"}}
    inspect = {**req, "action": "inspect"}
    assert call(tmp_path, {**inspect, "rows": [row, row]})[0]["issueCount"] == 1
    assert (
        call(tmp_path, {**inspect, "rows": [row, {**row, "prompt": "Other"}]})[0]["issueCount"] == 0
    )
    assert (
        call(tmp_path, {**inspect, "rows": [row, {**row, "prompt": "Other", "family": "two"}]})[0][
            "issueCount"
        ]
        == 1
    )
    version, _ = call(tmp_path, {**req, "action": "save", "rows": [row]})
    plan = {**req, **version, "action": "preview", "target": "gpu"}
    estimate, _ = call(tmp_path, plan, transfer=True)
    assert asset["path"] in estimate["files"]
    submit = {**plan, "action": "train", "settings": {"epochs": 2}, "token": estimate["token"]}
    _, [job] = call(tmp_path, submit, "submit", transfer=True, replies=[{"result": JOB}])
    frozen = Path(job["cwd"]) / asset["path"]
    assert frozen.read_bytes() == buf.getvalue()
    assert not call(tmp_path, plan, transfer=True)[0]["files"]
    original = (
        tmp_path
        / "maatml"
        / OWNER
        / "projects"
        / req["project"]
        / "media"
        / f"{asset['sha256']}.png"
    )
    original.write_bytes(b"changed")
    call(tmp_path, preview, error=True)
    call(tmp_path, plan, transfer=True, error=True)
    assert frozen.read_bytes() == buf.getvalue()


def test_training_augmentation_is_bounded_and_opt_in() -> None:
    assert not any("brightness" in arg for arg in staging.arguments("train", {}))
    args = staging.arguments("train", {"brightnessPercent": 10})
    assert "training.brightness_percent=10" in args
    for invalid in [True, -1, 21, 0.1]:
        with pytest.raises(ValueError, match="brightnessPercent"):
            staging.arguments("train", {"brightnessPercent": invalid})
