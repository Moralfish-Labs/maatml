"""A model folder's plugin packages, installed beside it rather than into MaatML's environment.

``model.yml`` names a requirements file under ``plugin_packages:``. ``install``
has uv put what those requirements need into ``output/plugin-packages/``,
leaving out every package the running environment already has, so MaatML's own
torch, transformers and numpy are the ones a plugin imports. ``activate``
appends that folder to ``sys.path`` before the plugins load. The environment
itself is never written, so a shared or read-only MaatML install serves models
whose plugins need different packages.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
import warnings
from importlib import metadata
from pathlib import Path
from typing import Any

from .config import ModelDefinition

PACKAGES_DIR = "plugin-packages"
STAMP = "maatml-plugin-packages.json"
STAMP_KIND = "maatml.plugin_packages/1"


class PluginPackagesError(RuntimeError):
    """The plugin packages could not be installed."""


def packages_dir(md: ModelDefinition) -> Path:
    """``output/plugin-packages/`` of the model folder."""
    return md.output_dir / PACKAGES_DIR


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _environment_packages() -> set[str]:
    names = {dist.metadata["Name"] for dist in metadata.distributions() if dist.metadata["Name"]}
    return {_normalize(name) for name in names}


def _maatml_packages() -> set[str]:
    """MaatML and the installed packages its requirements reach, with the extras installed here.

    Another host running the same MaatML extras has these; anything else this
    environment holds came from elsewhere and may be missing there.
    """
    try:
        from packaging.requirements import Requirement
    except ImportError:
        return _environment_packages()
    installed = {
        _normalize(dist.metadata["Name"]): dist
        for dist in metadata.distributions()
        if dist.metadata["Name"]
    }
    found: set[str] = set()
    pending: list[tuple[str, frozenset[str], bool]] = [("maatml", frozenset(), True)]
    while pending:
        name, extras, root = pending.pop()
        if name in found or name not in installed:
            continue
        found.add(name)
        for line in installed[name].requires or []:
            req = Requirement(line)
            child = _normalize(req.name)
            if req.marker is not None:
                envs = [{"extra": extra} for extra in (*extras, "")]
                # The root's own extras count when their packages are installed.
                root_extra = root and child in installed and "extra" in str(req.marker)
                if not root_extra and not any(req.marker.evaluate(env) for env in envs):
                    continue
            pending.append((child, frozenset(req.extras), False))
    return found


def _sha256(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _python() -> str:
    return f"{sys.version_info.major}.{sys.version_info.minor}"


def _platform_key(name: str) -> str:
    """``arch-os`` of a uv platform tag or a host; ``x86_64-manylinux_2_28`` is x86_64-linux."""
    arch, _, rest = name.lower().partition("-")
    arch = {"amd64": "x86_64", "arm64": "aarch64"}.get(arch, arch)
    for system, words in (
        ("linux", ("linux",)),
        ("darwin", ("darwin", "macos")),
        ("windows", ("windows", "win32")),
    ):
        if any(word in rest for word in words):
            return f"{arch}-{system}"
    return f"{arch}-{rest}"


def _host_platform() -> str:
    return f"{platform.machine()}-{sys.platform}"


def _stamp_fits(stamp: dict[str, Any], python: str, platform_name: str) -> bool:
    return stamp.get("python") == python and _platform_key(
        str(stamp.get("platform") or "")
    ) == _platform_key(platform_name)


def _read_stamp(target: Path) -> dict[str, Any] | None:
    try:
        stamp = json.loads((target / STAMP).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return stamp if isinstance(stamp, dict) else None


def _installed(target: Path) -> list[str]:
    found = []
    for info in sorted(target.glob("*.dist-info")):
        dist = metadata.Distribution.at(info)
        found.append(f"{dist.metadata['Name']}=={dist.version}")
    return found


def install(
    md: ModelDefinition,
    *,
    force: bool = False,
    python_version: str | None = None,
    python_platform: str | None = None,
) -> dict[str, Any]:
    """Install the declared plugin packages; skipped when the stamp already matches.

    ``python_version`` and ``python_platform`` install for another host, such as a
    Linux server that will receive the model folder; they default to this one.
    A new copy is built beside the old one and swapped in only when uv succeeds,
    so a failed install leaves the packages that were there.
    """
    spec = md.plugin_packages
    if spec is None:
        raise PluginPackagesError(f"{md.model_dir / 'model.yml'} declares no plugin_packages")
    requirements = md.resolve(spec.requirements)
    overrides = md.resolve(spec.overrides) if spec.overrides else None
    for path in (requirements, overrides):
        if path is not None and not path.is_file():
            raise PluginPackagesError(f"plugin_packages file not found: {path}")
    sources = [requirements] + ([overrides] if overrides else [])
    # For another host, only MaatML's own tree is sure to be there.
    cross = python_version is not None or python_platform is not None
    provided = _maatml_packages() if cross else _environment_packages()
    excluded = sorted(provided | {_normalize(name) for name in spec.excludes})
    requirements_sha = _sha256(sources)
    python = python_version or _python()
    platform_name = python_platform or _host_platform()
    target = packages_dir(md)
    stamp = _read_stamp(target)
    if (
        not force
        and stamp is not None
        and stamp.get("requirements_sha256") == requirements_sha
        and _stamp_fits(stamp, python, platform_name)
    ):
        return {**stamp, "skipped": True}
    uv = shutil.which("uv")
    if uv is None:
        raise PluginPackagesError("uv is needed to install plugin packages and is not on PATH")

    staging = md.output_dir / f".{PACKAGES_DIR}.new"
    excludes_file = md.output_dir / f".{PACKAGES_DIR}.excludes.txt"
    cache = md.output_dir / f".{PACKAGES_DIR}.uv-cache"
    shutil.rmtree(staging, ignore_errors=True)
    md.output_dir.mkdir(parents=True, exist_ok=True)
    excludes_file.write_text("".join(f"{name}\n" for name in excluded), encoding="utf-8")
    argv = [uv, "pip", "install", "--target", str(staging), "--python", sys.executable]
    argv += ["--cache-dir", str(cache), "-r", str(requirements), "--excludes", str(excludes_file)]
    if overrides is not None:
        argv += ["--overrides", str(overrides)]
    if python_version:
        argv += ["--python-version", python_version]
    if python_platform:
        argv += ["--python-platform", python_platform]
    try:
        result = subprocess.run(argv, check=False)
    finally:
        excludes_file.unlink(missing_ok=True)
        shutil.rmtree(cache, ignore_errors=True)
    if result.returncode != 0:
        shutil.rmtree(staging, ignore_errors=True)
        raise PluginPackagesError(f"uv pip install exited with {result.returncode}")

    record = {
        "kind": STAMP_KIND,
        "requirements": [str(path.relative_to(md.model_dir)) for path in sources],
        "requirements_sha256": requirements_sha,
        "python": python,
        "platform": platform_name,
        "excluded": excluded,
        "installed": _installed(staging),
    }
    (staging / STAMP).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    shutil.rmtree(target, ignore_errors=True)
    staging.rename(target)
    return {**record, "skipped": False}


def activate(md: ModelDefinition) -> None:
    """Append the installed plugin packages to ``sys.path``, warning when they are stale.

    Packages installed for another Python or platform are left off the path.
    """
    if md.plugin_packages is None:
        return
    target = packages_dir(md)
    stamp = _read_stamp(target)
    if stamp is None or not _stamp_fits(stamp, _python(), _host_platform()):
        return
    spec = md.plugin_packages
    sources = [md.resolve(spec.requirements)]
    if spec.overrides:
        sources.append(md.resolve(spec.overrides))
    current = _sha256(sources) if all(path.is_file() for path in sources) else None
    if current is not None and stamp.get("requirements_sha256") != current:
        warnings.warn(
            f"{target} was installed from other requirements; run `maatml packages {md.model_dir}`",
            stacklevel=2,
        )
    if str(target) not in sys.path:
        sys.path.append(str(target))
