"""Per-row prediction cache written beside an eval report.

``evaluate --cache`` keeps what the predictor said for every row, with the
validator's verdict and the row's own metadata, keyed to the split it was
measured on. Floor derivation and threshold sweeps read this file instead of
re-running inference, so a derived number always comes from the same
predictions the report did. A row also keeps the whole verdict (the
validator's extras and the layers its ``ok`` requires), so ``evaluate
--rescore`` can rebuild the report over another population without running
the predictor or the validator again.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

from ..utils.io import write_jsonl_atomic
from ..validation.base import ValidationError, ValidationResult

PREDICTIONS_KIND = "maatml.predictions/1"


class PredictionsError(ValueError):
    """The cache file is not one this version of maatml wrote, or is torn."""


def predictions_path(report_path: str | Path) -> Path:
    report_path = Path(report_path)
    return report_path.with_name(report_path.stem + ".predictions.jsonl")


def _json_safe(value: Any) -> Any:
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return None
    return value


def prediction_row(
    *,
    row: dict[str, Any],
    gen_text: str,
    result: Any,
    latency_ms: float,
    drop_fields: Iterable[str] = (),
    prediction_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One cache line: the row minus its request payload, plus the verdict."""
    dropped = set(drop_fields)
    kept = {k: v for k, v in row.items() if k not in dropped}
    parsed = getattr(result, "parsed", None)
    extras = getattr(result, "extras", None) or {}
    required = getattr(result, "required_layers", None)
    cached = {
        "sample_id": row.get("sample_id"),
        "row": kept,
        "output": gen_text,
        "ok": bool(result.ok),
        "passed_layers": sorted(int(layer) for layer in result.passed_layers),
        "required_layers": (
            sorted(int(layer) for layer in required) if required is not None else None
        ),
        "n_layers": getattr(result, "n_layers", None),
        "errors": [
            {
                "layer": e.layer,
                "code": e.code,
                "message": e.message,
                "location": e.location,
                "hint": getattr(e, "hint", None),
            }
            for e in result.errors
        ],
        "parsed": _json_safe(parsed),
        "extras": _json_safe(dict(extras)),
        "latency_ms": float(latency_ms),
    }
    # What could not be kept as JSON; a re-score refuses a row that lost part of its verdict.
    lost = [
        name
        for name, value, kept_value in (
            ("parsed", parsed, cached["parsed"]),
            ("extras", extras, cached["extras"]),
        )
        if value and kept_value is None
    ]
    if lost:
        cached["unserializable"] = lost
    if prediction_context:
        cached["prediction_context"] = json.loads(json.dumps(prediction_context, allow_nan=False))
    return cached


def write_predictions(
    path: str | Path, *, header: dict[str, Any], rows: Iterable[dict[str, Any]]
) -> Path:
    rows = list(rows)
    head = {"kind": PREDICTIONS_KIND, "n": len(rows), **header}

    def _lines() -> Iterator[dict[str, Any]]:
        yield head
        yield from rows

    return write_jsonl_atomic(path, _lines())


def read_predictions(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Header and rows, refusing a file that is not a complete predictions cache."""
    path = Path(path)
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise PredictionsError(f"{path}: empty predictions cache")
    try:
        header = json.loads(lines[0])
    except json.JSONDecodeError as exc:
        raise PredictionsError(f"{path}: unreadable header: {exc}") from exc
    if not isinstance(header, dict) or header.get("kind") != PREDICTIONS_KIND:
        raise PredictionsError(
            f"{path}: not a {PREDICTIONS_KIND} file (kind={header.get('kind')!r})"
            if isinstance(header, dict)
            else f"{path}: header is not an object"
        )
    rows = [json.loads(line) for line in lines[1:]]
    expected = header.get("n")
    if expected != len(rows):
        raise PredictionsError(
            f"{path}: header says n={expected} but {len(rows)} rows follow; "
            "the cache is torn or was edited"
        )
    return header, rows


def cached_result(entry: dict[str, Any], *, where: str) -> ValidationResult:
    """The validator's verdict on one cached row, as it was when the row was measured.

    A row written before maatml kept the validator's extras, or whose verdict
    held something that is not JSON, cannot be re-scored: metrics may read
    exactly the part that is missing.
    """
    if "extras" not in entry:
        raise PredictionsError(
            f"{where}: the cache predates kept validator extras; evaluate the run again "
            "with --cache to re-score it"
        )
    lost = entry.get("unserializable") or []
    if lost:
        raise PredictionsError(
            f"{where}: the validator's {', '.join(lost)} was not JSON and was not kept; "
            "this row cannot be re-scored"
        )
    required: Optional[list[int]] = entry.get("required_layers")
    result = ValidationResult(
        raw_output=str(entry.get("output") or ""),
        parsed=entry.get("parsed"),
        errors=[
            ValidationError(
                layer=int(error["layer"]),
                code=str(error["code"]),
                message=str(error["message"]),
                location=error.get("location"),
                hint=error.get("hint"),
            )
            for error in entry.get("errors") or []
        ],
        passed_layers={int(layer) for layer in entry.get("passed_layers") or []},
        extras=dict(entry.get("extras") or {}),
        required_layers=set(required) if required is not None else None,
        n_layers=entry.get("n_layers"),
    )
    if result.ok != bool(entry.get("ok")):
        raise PredictionsError(
            f"{where}: the cached verdict ok={entry.get('ok')} does not follow from its "
            "layers and errors; the cache was edited or written by another validator"
        )
    return result
