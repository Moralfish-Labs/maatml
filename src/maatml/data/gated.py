"""Shared generate → validate → accept/reject corpus builder."""

from __future__ import annotations

from typing import Any, Callable, Optional

GenerateFn = Callable[[], Optional[dict[str, Any]]]
ValidateFn = Callable[[dict[str, Any]], bool]


class GenerationAbort(RuntimeError):
    """A generator gave up (e.g. the teacher endpoint keeps failing).

    Raised through :func:`build_gated_corpus` instead of being recorded as one
    more rejected row, so a dead endpoint stops the run immediately rather
    than burning the whole attempts cap and reporting "0 accepted".
    """


class GeneratorExhausted(Exception):
    """A generator has no candidates left.

    Raised by ``generate_fn`` when a finite pool runs out, so the loop ends
    there as a finished run instead of asking for candidates that will never
    come until the attempts cap. It is not counted as a try or a reject.
    """


def build_gated_corpus(
    *,
    generate_fn: GenerateFn,
    validate_fn: ValidateFn,
    target_n: int,
    max_attempts: Optional[int] = None,
    on_reject: Optional[Callable[[dict[str, Any], Any], None]] = None,
    on_accept: Optional[Callable[[dict[str, Any]], None]] = None,
    is_duplicate: Optional[Callable[[dict[str, Any]], bool]] = None,
    on_progress: Optional[Callable[[int, int, int], None]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Loop until ``target_n`` accepted rows or ``max_attempts`` exhausted.

    ``generate_fn`` returns a candidate row (or ``None`` to skip).
    ``validate_fn`` returns True to accept. Rejected rows (generate-None skips
    are not recorded) are collected for reporting.

    Each accepted row goes to ``on_accept`` and each rejected one to
    ``on_reject`` (with the exception, if one was raised) as soon as it is
    judged, so a caller can keep them on disk while the loop runs. A
    candidate ``is_duplicate`` reports as already held is neither validated
    nor counted toward ``target_n``. ``on_progress`` receives
    ``(tries, accepted, rejected)`` after every try. A ``generate_fn`` that
    raises :class:`GeneratorExhausted` ends the loop.

    Returns ``(accepted, rejected)``.
    """
    if target_n < 0:
        raise ValueError(f"target_n must be >= 0; got {target_n}")
    attempts_cap = max_attempts if max_attempts is not None else max(target_n * 20, 1)

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    attempts = 0

    def _reject(row: dict[str, Any], exc: Any) -> None:
        rejected.append(row)
        if on_reject is not None:
            on_reject(row, exc)

    while len(accepted) < target_n and attempts < attempts_cap:
        try:
            _try_one(generate_fn, validate_fn, is_duplicate, on_accept, accepted, _reject)
        except GeneratorExhausted:
            break
        attempts += 1
        if on_progress is not None:
            on_progress(attempts, len(accepted), len(rejected))

    return accepted, rejected


def _try_one(
    generate_fn: GenerateFn,
    validate_fn: ValidateFn,
    is_duplicate: Optional[Callable[[dict[str, Any]], bool]],
    on_accept: Optional[Callable[[dict[str, Any]], None]],
    accepted: list[dict[str, Any]],
    reject: Callable[[dict[str, Any], Any], None],
) -> None:
    """Generate one candidate and judge it."""
    try:
        row = generate_fn()
    except (GenerationAbort, GeneratorExhausted):
        raise
    except Exception as exc:  # noqa: BLE001  treat generate errors as rejects
        reject({"error": str(exc), "_generate_failed": True}, exc)
        return
    if row is None:
        return
    if is_duplicate is not None and is_duplicate(row):
        return
    try:
        ok = bool(validate_fn(row))
    except Exception as exc:  # noqa: BLE001
        row = dict(row)
        row["_validate_error"] = str(exc)
        reject(row, exc)
        return
    if not ok:
        reject(row, None)
        return
    accepted.append(row)
    if on_accept is not None:
        on_accept(row)
