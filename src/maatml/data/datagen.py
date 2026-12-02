"""Datagen orchestration: registered generators + optional teacher."""

from __future__ import annotations

import contextlib
import inspect
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Callable, Optional

from rich.console import Console

from ..config import ModelDefinition, get_dataset_cfg
from ..registry import GENERATORS, VALIDATORS
from ..utils.io import iter_jsonl, write_jsonl_atomic
from .gated import GenerationAbort, GeneratorExhausted, build_gated_corpus
from .ingest import _row_id
from .teacher import TeacherClient

console = Console()


class DatagenConfigError(ValueError):
    """Raised when datagen is asked to run without a usable validator.

    Mirrors GateConfigError: datagen must not silently accept every row. A
    missing evaluation.validator is a configuration error unless the caller
    explicitly opts into an ungated run with allow_ungated.
    """


def _default_validate_fn(
    model_def: ModelDefinition,
    *,
    allow_ungated: bool = False,
) -> Callable[[dict[str, Any]], bool]:
    cfg = get_dataset_cfg(model_def)
    validator_name = (model_def.evaluation or {}).get("validator")
    if not validator_name:
        if allow_ungated:
            return lambda _row: True
        raise DatagenConfigError(
            "datagen requires evaluation.validator so every seed row is gated by "
            "the same validator used in eval and serve. Add evaluation.validator "
            "to model.yml, or pass --allow-ungated to accept every generated row "
            "(the run and its dataset card are then marked UNGATED)."
        )
    try:
        validate = VALIDATORS.require(str(validator_name))
    except KeyError as exc:
        raise DatagenConfigError(
            f"evaluation.validator={validator_name!r} is not a registered "
            f"validator (known: {', '.join(VALIDATORS.names()) or '(none)'}). "
            "Register it via @register_validator or a model.yml plugins: entry. "
            "--allow-ungated does not bypass a misconfigured validator."
        ) from exc
    schema_path = model_def.resolve(cfg["schema"]) if isinstance(cfg.get("schema"), str) else None
    contracts_path = (
        model_def.resolve(cfg["contracts"]) if isinstance(cfg.get("contracts"), str) else None
    )
    target_field = str(cfg.get("target_field") or "target")
    request_field = str(cfg.get("request_field") or cfg.get("raw_field") or "request")

    def _fn(row: dict[str, Any]) -> bool:
        gold = row.get(target_field)
        if gold is None:
            return False
        raw = gold if isinstance(gold, str) else json.dumps(gold)
        result = validate(
            raw,
            schema_path=schema_path,
            contracts_path=contracts_path,
            user_prompt=row.get(request_field),
        )
        if result.ok:
            return True
        # Attach structured errors so datagen reject reports say what failed
        # and how to fix it (same shape as eval sample_failures / serve 422).
        row["_validation_errors"] = [
            {
                "layer": e.layer,
                "code": e.code,
                "message": e.message,
                "location": e.location,
                "hint": e.hint,
            }
            for e in result.errors
        ]
        return False

    return _fn


MAX_CONSECUTIVE_TEACHER_FAILURES = 5


def _teacher_generate_fn(
    model_def: ModelDefinition,
    teacher: TeacherClient,
    *,
    seed: int,
    stats: dict[str, Any],
    max_consecutive_failures: int = MAX_CONSECUTIVE_TEACHER_FAILURES,
) -> Callable[[], Optional[dict[str, Any]]]:
    """Teacher-backed generator that counts and surfaces its failures.

    Swallowing every exception into ``None`` made a dead endpoint or a bad API
    key look like a generator that simply produced nothing: datagen burned the
    whole attempts cap and reported "0 accepted" with no reason. Failures are
    counted, the first exception is kept, and K consecutive failures abort.
    """
    cfg = get_dataset_cfg(model_def)
    target_field = str(cfg.get("target_field") or "target")
    request_field = str(cfg.get("request_field") or cfg.get("raw_field") or "request")
    counter = {"n": 0}

    system = (
        f"You generate training samples for the MaatML model {model_def.identity}. "
        f"Return a single JSON object with keys '{request_field}' and '{target_field}'. "
        "No markdown fences."
    )

    def _fn() -> Optional[dict[str, Any]]:
        counter["n"] += 1
        user = (
            f"Propose sample #{counter['n']} (seed hint={seed}). "
            f"Task={model_def.task or model_def.architecture}."
        )
        try:
            row = teacher.propose_json_row(system, user)
        except Exception as exc:  # noqa: BLE001
            stats["failures"] += 1
            stats["consecutive"] += 1
            if stats["first_error"] is None:
                stats["first_error"] = f"{type(exc).__name__}: {exc}"
            if stats["consecutive"] >= max_consecutive_failures:
                raise GenerationAbort(
                    f"teacher failed {stats['consecutive']} times in a row "
                    f"({stats['failures']} total); first error: "
                    f"{stats['first_error']}"
                ) from exc
            return None
        stats["consecutive"] = 0
        if not isinstance(row, dict):
            stats["malformed"] += 1
            return None
        row.setdefault("sample_id", f"teacher-{seed}-{counter['n']}")
        row.setdefault("source", "teacher")
        # Teacher rows share one source and carry no family, so they would all
        # hash into a single split group. Give each row its own identity.
        row.setdefault("family", str(row["sample_id"]))
        return row

    return _fn


PROGRESS_INTERVAL_S = 60.0


@dataclass(frozen=True)
class DatagenPaths:
    """Where a datagen run writes: the rows, the rows kept so far, rejects, card."""

    out: Path
    partial: Path
    rejected: Path
    card: Path


def datagen_paths(
    model_def: ModelDefinition, out_path: Optional[str | Path] = None
) -> DatagenPaths:
    """The files a datagen run into ``out_path`` (or ``dataset.seed_samples``) writes."""
    cfg = get_dataset_cfg(model_def)
    seed_rel = cfg.get("seed_samples") or "datasets/samples/seed_samples.jsonl"
    dest = Path(out_path) if out_path else model_def.resolve(str(seed_rel))
    return DatagenPaths(
        out=dest,
        partial=dest.with_name(dest.stem + ".datagen_partial.jsonl"),
        rejected=dest.with_name(dest.stem + ".datagen_rejected.jsonl"),
        card=dest.with_name(dest.stem + ".datagen_card.md"),
    )


class _Progress:
    """Prints how far a run is and how long it has left, at most once an interval.

    The time left comes from this run's own tries and acceptance rate, as
    ``evaluate`` does, never from a rate measured on another machine.
    """

    def __init__(
        self,
        *,
        target: int,
        cap: int,
        resumed: int,
        interval_s: float,
        clock: Callable[[], float],
        remaining: Optional[Callable[[], int]] = None,
    ) -> None:
        self.target = target
        self.cap = cap
        self.resumed = resumed
        self.remaining = remaining
        self.interval_s = interval_s
        self.clock = clock
        self.start = clock()
        self.last: Optional[float] = None

    def report(
        self,
        tries: int,
        accepted: int,
        rejected: int,
        duplicates: int,
        *,
        final: bool = False,
    ) -> None:
        now = self.clock()
        if not final and self.last is not None and now - self.last < self.interval_s:
            return
        self.last = now
        per_try = (now - self.start) / tries if tries else 0.0
        line = (
            f"[cyan]datagen[/] {accepted}/{self.target} accepted  {rejected} rejected  "
            f"{duplicates} duplicates  {tries} tried  {per_try:.1f}s a try"
        )
        need = self.target - accepted
        if not final and need > 0:
            tries_left = max(self.cap - tries, 0)
            if self.remaining is not None:
                # A finite generator says how many candidates it has left.
                tries_left = min(tries_left, max(int(self.remaining()), 0))
            new = accepted - self.resumed
            if new > 0:
                tries_left = min(tries_left, math.ceil(need * tries / new))
                line += f"  ~{per_try * tries_left / 60.0:.0f}m left"
            else:
                line += f"  at most ~{per_try * tries_left / 60.0:.0f}m left"
        console.print(line)


def _declared(factory: Callable[..., Any], name: str) -> bool:
    """Whether a generator factory declares ``name`` (``**kwargs`` alone does not)."""
    try:
        params = inspect.signature(factory).parameters
    except (TypeError, ValueError):
        return False
    param = params.get(name)
    return param is not None and param.kind in (
        inspect.Parameter.KEYWORD_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    )


def _append_row(handle: IO[str], row: dict[str, Any]) -> None:
    """One row to an open JSONL file, flushed so a killed run still leaves it."""
    handle.write(json.dumps(row, sort_keys=True) + "\n")
    handle.flush()


def _rejected_ids(report: Path, dropped: list[dict[str, Any]]) -> frozenset[str]:
    """Sample ids the run being resumed rejected, from its report and the re-judging."""
    rows = (kept_rows(report) if report.is_file() else []) + dropped
    return frozenset(str(row["sample_id"]) for row in rows if row.get("sample_id"))


def kept_rows(path: Path) -> list[dict[str, Any]]:
    """A stopped run's kept rows, without a last line the stop cut short."""
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows: list[dict[str, Any]] = []
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                break
            raise
    return rows


def run_datagen(
    model_def: ModelDefinition,
    *,
    target: int = 100,
    seed: int = 0,
    out_path: Optional[str | Path] = None,
    use_teacher: bool = False,
    max_attempts: Optional[int] = None,
    append: bool = True,
    allow_ungated: bool = False,
    resume: bool = False,
    progress_interval_s: float = PROGRESS_INTERVAL_S,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Generate validator-gated seed rows via a registered generator or teacher.

    Each accepted row is written to ``<out>.datagen_partial.jsonl`` and each
    rejected one to ``<out>.datagen_rejected.jsonl`` as soon as it is judged,
    so a run that stops keeps what it made. The output file is replaced only
    when the run finishes. ``resume`` takes a stopped run's kept rows (judged
    again by the validator) toward ``target``; without it a stopped run's rows
    are refused rather than overwritten. ``target`` counts new rows: a
    candidate already in the output (when appending) is a duplicate.
    """
    cfg = get_dataset_cfg(model_def)
    paths = datagen_paths(model_def, out_path)
    dest = paths.out
    dest.parent.mkdir(parents=True, exist_ok=True)

    validator_name = (model_def.evaluation or {}).get("validator")
    gated = bool(validator_name)
    validate_fn = _default_validate_fn(model_def, allow_ungated=allow_ungated)

    left_over = paths.partial.is_file() and paths.partial.stat().st_size > 0
    if left_over and not resume:
        held = len(kept_rows(paths.partial))
        raise DatagenConfigError(
            f"a stopped datagen run left {held} accepted rows in {paths.partial}. "
            "Pass --resume to keep them and continue, or remove the file to start over."
        )

    existing = list(iter_jsonl(dest)) if (append and dest.is_file()) else []
    seen = {_row_id(row) for row in existing}

    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    duplicates = 0
    if left_over:
        for row in kept_rows(paths.partial):
            rid = _row_id(row)
            if rid in seen:
                duplicates += 1
            elif validate_fn(row):
                seen.add(rid)
                kept.append(row)
            else:
                dropped.append(row)
        # Only rows the validator still accepts stay in the stopped run's file.
        write_jsonl_atomic(paths.partial, kept)

    teacher_stats: dict[str, Any] = {
        "failures": 0,
        "consecutive": 0,
        "malformed": 0,
        "first_error": None,
    }
    if use_teacher:
        teacher = TeacherClient()
        generate_fn = _teacher_generate_fn(model_def, teacher, seed=seed, stats=teacher_stats)
        gen_name = "teacher"
    else:
        raw_gen = cfg.get("generator")
        if not raw_gen:
            raise KeyError(
                "No dataset.generator in model.yml and --teacher not set. "
                "Set dataset.generator to a registered name (e.g. synthetic_scenes) "
                "or pass --teacher. Register custom generators with "
                "@register_generator."
            )
        gen_name = str(raw_gen)
        factory = GENERATORS.require(gen_name)
        known: dict[str, Any] = {}
        if _declared(factory, "existing_ids"):
            known["existing_ids"] = frozenset(seen)
        if _declared(factory, "rejected_ids"):
            rejected_ids = _rejected_ids(paths.rejected, dropped) if resume else frozenset()
            known["rejected_ids"] = rejected_ids
        generate_fn = factory(model_def, seed=seed, **known)

    remaining_fn = getattr(generate_fn, "remaining", None)
    exhausted = {"value": False}
    source_fn = generate_fn

    def _generate() -> Optional[dict[str, Any]]:
        try:
            return source_fn()
        except GeneratorExhausted:
            exhausted["value"] = True
            raise

    remaining = max(target - len(kept), 0)
    cap = max_attempts if max_attempts is not None else max(remaining * 20, 1)
    progress = _Progress(
        target=target,
        cap=cap,
        resumed=len(kept),
        interval_s=progress_interval_s,
        clock=clock,
        remaining=remaining_fn if callable(remaining_fn) else None,
    )
    counts = {"tries": 0, "duplicates": duplicates, "rejected": len(dropped)}

    def _is_duplicate(row: dict[str, Any]) -> bool:
        if _row_id(row) in seen:
            counts["duplicates"] += 1
            return True
        return False

    accepted: list[dict[str, Any]] = []
    stopped: Optional[BaseException] = None
    reject_mode = "a" if resume else "w"
    with (
        open(paths.partial, "a", encoding="utf-8") as kept_out,
        open(paths.rejected, reject_mode, encoding="utf-8") as rejected_out,
    ):
        for row in dropped:
            _append_row(rejected_out, row)

        def _on_accept(row: dict[str, Any]) -> None:
            seen.add(_row_id(row))
            _append_row(kept_out, row)

        def _on_reject(row: dict[str, Any], _exc: Any) -> None:
            counts["rejected"] += 1
            _append_row(rejected_out, row)

        def _on_progress(tries: int, n_accepted: int, _n_rejected: int) -> None:
            counts["tries"] = tries
            progress.report(tries, len(kept) + n_accepted, counts["rejected"], counts["duplicates"])

        try:
            accepted, _ = build_gated_corpus(
                generate_fn=_generate,
                validate_fn=validate_fn,
                target_n=remaining,
                max_attempts=cap,
                on_accept=_on_accept,
                on_reject=_on_reject,
                is_duplicate=_is_duplicate,
                on_progress=_on_progress,
            )
        except BaseException as exc:  # noqa: BLE001  record the stop, then re-raise it
            stopped = exc

    if stopped is not None:
        held = len(kept_rows(paths.partial))
        reason = type(stopped).__name__ + (f": {stopped}" if str(stopped) else "")
        with contextlib.suppress(OSError):
            _write_datagen_card(
                dest,
                generator=gen_name,
                validator=str(validator_name) if validator_name else None,
                gated=gated,
                accepted=held,
                rejected=counts["rejected"],
                duplicates=counts["duplicates"],
                seed_written=False,
                protected_existing=dest.is_file(),
                append=append,
                teacher_stats=teacher_stats if use_teacher else None,
                tries=counts["tries"],
                resumed=len(kept),
                stopped=reason,
                partial=paths.partial,
            )
        raise stopped

    progress.report(
        counts["tries"],
        len(kept) + len(accepted),
        counts["rejected"],
        counts["duplicates"],
        final=True,
    )
    rows = kept + accepted
    if counts["rejected"] == 0:
        # A stale report from a previous run would otherwise be read as this
        # run's rejects.
        paths.rejected.unlink(missing_ok=True)

    # D2: never truncate or rewrite a non-empty seed file when nothing was
    # accepted. A validator that rejected everything (or an empty run) must not
    # destroy a hand-curated corpus.
    seed_existing_nonempty = dest.is_file() and dest.stat().st_size > 0
    if rows:
        write_jsonl_atomic(dest, existing + rows)
        seed_written = True
        protected_existing = False
    else:
        seed_written = False
        protected_existing = seed_existing_nonempty
    paths.partial.unlink(missing_ok=True)

    card_path = _write_datagen_card(
        dest,
        generator=gen_name,
        validator=str(validator_name) if validator_name else None,
        gated=gated,
        accepted=len(rows),
        rejected=counts["rejected"],
        duplicates=counts["duplicates"],
        seed_written=seed_written,
        protected_existing=protected_existing,
        append=append,
        teacher_stats=teacher_stats if use_teacher else None,
        tries=counts["tries"],
        resumed=len(kept),
        exhausted=exhausted["value"],
    )

    return {
        "generator": gen_name,
        "validator": str(validator_name) if validator_name else None,
        "gated": gated,
        "accepted": len(rows),
        "resumed": len(kept),
        "rejected": counts["rejected"],
        "duplicates": counts["duplicates"],
        "tries": counts["tries"],
        "exhausted": exhausted["value"],
        "teacher_failures": teacher_stats["failures"] if use_teacher else 0,
        "seed_written": seed_written,
        "protected_existing": protected_existing,
        "out_path": str(dest),
        "reject_path": str(paths.rejected) if counts["rejected"] else None,
        "card_path": str(card_path),
    }


def _write_datagen_card(
    dest: Path,
    *,
    generator: str,
    validator: Optional[str],
    gated: bool,
    accepted: int,
    rejected: int,
    seed_written: bool,
    protected_existing: bool,
    append: bool,
    duplicates: int = 0,
    teacher_stats: Optional[dict[str, Any]] = None,
    tries: int = 0,
    resumed: int = 0,
    stopped: Optional[str] = None,
    partial: Optional[Path] = None,
    exhausted: bool = False,
) -> Path:
    """Write a provenance card next to the seed file recording gate status."""
    status = "GATED" if gated else "UNGATED"
    lines = [
        f"# datagen card: {dest.name}",
        "",
        f"- status: {status}",
        f"- generator: {generator}",
        f"- validator: {validator or 'none (UNGATED)'}",
        f"- run: {'stopped (' + stopped + ')' if stopped else 'complete'}",
        f"- tries: {tries}",
        f"- {'kept' if stopped else 'accepted'}: {accepted}",
        f"- resumed: {resumed}",
        f"- generator_exhausted: {exhausted}",
        f"- rejected: {rejected}",
        f"- duplicates_skipped: {duplicates}",
        f"- append: {append}",
        f"- seed_written: {seed_written}",
        f"- protected_existing_seed: {protected_existing}",
    ]
    if teacher_stats is not None:
        lines += [
            f"- teacher_failures: {teacher_stats['failures']}",
            f"- teacher_malformed_rows: {teacher_stats['malformed']}",
            f"- teacher_first_error: {teacher_stats['first_error'] or 'none'}",
        ]
    if stopped:
        lines += [
            "",
            (
                "The run stopped before its target. Its accepted rows are kept in "
                f"{partial.name if partial else 'the partial file'}; the output file "
                "was not changed. Run datagen again with --resume to continue from them."
            ),
        ]
    if not gated:
        lines += [
            "",
            (
                "This corpus was generated WITHOUT a validator (--allow-ungated). "
                "Rows are not validator-gated; review before training."
            ),
        ]
    card = dest.with_name(dest.stem + ".datagen_card.md")
    card.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return card
