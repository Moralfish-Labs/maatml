"""A model folder's plugin packages: installed beside the folder, found when its plugins load."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from maatml import plugin_packages
from maatml.config import load_model_def


def write_model(root: Path, packages: str = "") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "model.yml").write_text(
        "name: demo\nmodel_id: demo\narchitecture: causal_sft\n" + packages, encoding="utf-8"
    )
    return root


DECLARED = (
    "plugin_packages:\n"
    "  requirements: plugin/requirements.txt\n"
    "  overrides: plugin/overrides.txt\n"
    "  excludes: [gradio]\n"
)


@pytest.fixture
def model(tmp_path: Path) -> Path:
    root = write_model(tmp_path / "demo", DECLARED)
    (root / "plugin").mkdir()
    (root / "plugin" / "requirements.txt").write_text("speechpkg==1.0\n", encoding="utf-8")
    (root / "plugin" / "overrides.txt").write_text("speechdep==2.0\n", encoding="utf-8")
    return root


@pytest.fixture
def fake_uv(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    calls: list[list[str]] = []

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        calls.append(argv)
        target = Path(argv[argv.index("--target") + 1])
        (target / "speechpkg-1.0.dist-info").mkdir(parents=True)
        (target / "speechpkg-1.0.dist-info" / "METADATA").write_text(
            "Name: speechpkg\nVersion: 1.0\n", encoding="utf-8"
        )
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(plugin_packages.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(plugin_packages.subprocess, "run", run)
    return calls


def test_install_adds_only_what_the_environment_lacks(
    model: Path, fake_uv: list[list[str]]
) -> None:
    md = load_model_def(model, load_plugins=False)
    record = plugin_packages.install(md)

    argv = fake_uv[0]
    assert argv[:3] == ["/bin/uv", "pip", "install"]
    assert argv[argv.index("--python") + 1] == sys.executable
    assert argv[argv.index("-r") + 1] == str(model / "plugin" / "requirements.txt")
    assert argv[argv.index("--overrides") + 1] == str(model / "plugin" / "overrides.txt")
    excludes = Path(argv[argv.index("--excludes") + 1])
    assert not excludes.exists()
    assert "pydantic" in record["excluded"] and "gradio" in record["excluded"]
    assert record["installed"] == ["speechpkg==1.0"]

    target = plugin_packages.packages_dir(md)
    stamp = json.loads((target / plugin_packages.STAMP).read_text(encoding="utf-8"))
    assert stamp["requirements_sha256"] == record["requirements_sha256"]
    assert stamp["python"] == f"{sys.version_info.major}.{sys.version_info.minor}"


def test_a_second_install_of_the_same_requirements_does_nothing(
    model: Path, fake_uv: list[list[str]]
) -> None:
    md = load_model_def(model, load_plugins=False)
    plugin_packages.install(md)
    assert plugin_packages.install(md)["skipped"] is True
    assert len(fake_uv) == 1
    (model / "plugin" / "requirements.txt").write_text("speechpkg==1.1\n", encoding="utf-8")
    plugin_packages.install(md)
    assert len(fake_uv) == 2


def test_a_failed_install_keeps_the_packages_already_there(
    model: Path, fake_uv: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    md = load_model_def(model, load_plugins=False)
    plugin_packages.install(md)
    (model / "plugin" / "requirements.txt").write_text("speechpkg==1.1\n", encoding="utf-8")

    def fail(argv: list[str], **_: object) -> subprocess.CompletedProcess:
        return subprocess.CompletedProcess(argv, 2)

    monkeypatch.setattr(plugin_packages.subprocess, "run", fail)
    with pytest.raises(plugin_packages.PluginPackagesError):
        plugin_packages.install(md)
    assert (plugin_packages.packages_dir(md) / "speechpkg-1.0.dist-info").is_dir()


def test_install_needs_uv(model: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(plugin_packages.shutil, "which", lambda name: None)
    with pytest.raises(plugin_packages.PluginPackagesError, match="uv"):
        plugin_packages.install(load_model_def(model, load_plugins=False))


def test_loading_the_model_finds_its_installed_packages(
    model: Path, fake_uv: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    md = load_model_def(model, load_plugins=False)
    plugin_packages.install(md)
    target = str(plugin_packages.packages_dir(md))
    assert target not in sys.path

    load_model_def(model)
    # Appended, so a package the environment already has always wins.
    assert sys.path[-1] == target


def test_a_model_without_plugin_packages_needs_no_install(tmp_path: Path) -> None:
    md = load_model_def(write_model(tmp_path / "plain"), load_plugins=False)
    assert md.plugin_packages is None
    with pytest.raises(plugin_packages.PluginPackagesError, match="plugin_packages"):
        plugin_packages.install(md)


def test_the_packages_command_installs_and_reports(model: Path, fake_uv: list[list[str]]) -> None:
    from typer.testing import CliRunner

    from maatml.cli import app

    first = CliRunner().invoke(app, ["packages", str(model)])
    assert first.exit_code == 0, first.output
    assert "installed" in first.output and "speechpkg==1.0" in first.output
    again = CliRunner().invoke(app, ["packages", str(model)])
    assert again.exit_code == 0 and "up to date" in again.output
    assert len(fake_uv) == 1


def test_validate_names_a_missing_requirements_file(model: Path) -> None:
    from maatml.scaffold import validate_model_dir

    (model / "plugin" / "overrides.txt").unlink()
    errors = validate_model_dir(model, load_plugins=False)
    assert any("plugin_packages.overrides" in err for err in errors)


def test_install_for_another_host_passes_the_target_to_uv(
    model: Path, fake_uv: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    md = load_model_def(model, load_plugins=False)
    record = plugin_packages.install(
        md, python_version="3.12", python_platform="x86_64-manylinux_2_28"
    )
    argv = fake_uv[0]
    assert argv[argv.index("--python-version") + 1] == "3.12"
    assert argv[argv.index("--python-platform") + 1] == "x86_64-manylinux_2_28"
    assert record["python"] == "3.12" and record["platform"] == "x86_64-manylinux_2_28"

    # The Linux server's own `maatml packages` finds the shipped copy and does nothing.
    monkeypatch.setattr(plugin_packages, "_python", lambda: "3.12")
    monkeypatch.setattr(plugin_packages, "_host_platform", lambda: "x86_64-linux")
    monkeypatch.setattr(plugin_packages.shutil, "which", lambda name: None)
    assert plugin_packages.install(md)["skipped"] is True
    load_model_def(model)
    assert sys.path[-1] == str(plugin_packages.packages_dir(md))


def test_packages_for_another_platform_stay_off_the_path(
    model: Path, fake_uv: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    md = load_model_def(model, load_plugins=False)
    plugin_packages.install(md, python_version="3.12", python_platform="x86_64-manylinux_2_28")
    monkeypatch.setattr(plugin_packages, "_host_platform", lambda: "arm64-darwin")
    load_model_def(model)
    assert str(plugin_packages.packages_dir(md)) not in sys.path


def test_a_cross_install_leaves_out_only_what_maatml_brings(
    model: Path, fake_uv: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The target host has MaatML's own dependency tree, not whatever else this machine holds.
    monkeypatch.setattr(plugin_packages, "_environment_packages", lambda: {"torch", "cffi"})
    monkeypatch.setattr(plugin_packages, "_maatml_packages", lambda: {"maatml", "torch"})
    md = load_model_def(model, load_plugins=False)
    record = plugin_packages.install(
        md, python_version="3.12", python_platform="x86_64-manylinux_2_28"
    )
    assert record["excluded"] == ["gradio", "maatml", "torch"]
    assert "cffi" not in record["excluded"]


def test_a_local_install_still_leaves_out_everything_installed_here(
    model: Path, fake_uv: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(plugin_packages, "_environment_packages", lambda: {"torch", "cffi"})
    md = load_model_def(model, load_plugins=False)
    assert plugin_packages.install(md)["excluded"] == ["cffi", "gradio", "torch"]


def test_maatml_packages_follow_its_requirements() -> None:
    found = plugin_packages._maatml_packages()
    assert {"maatml", "pydantic", "pyyaml", "typer"} <= found
    assert found <= plugin_packages._environment_packages()
