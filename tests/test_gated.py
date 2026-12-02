"""Shared gated corpus builder."""

from __future__ import annotations

from maatml.data.gated import build_gated_corpus


def test_gated_corpus_accept_reject() -> None:
    counter = {"n": 0}

    def generate():
        counter["n"] += 1
        return {"id": counter["n"], "ok": counter["n"] % 2 == 0}

    def validate(row):
        return bool(row.get("ok"))

    accepted, rejected = build_gated_corpus(
        generate_fn=generate,
        validate_fn=validate,
        target_n=3,
        max_attempts=20,
    )
    assert len(accepted) == 3
    assert all(r["ok"] for r in accepted)
    assert rejected
    assert all(not r["ok"] for r in rejected)


def test_gated_corpus_respects_max_attempts() -> None:
    def generate():
        return {"ok": False}

    accepted, rejected = build_gated_corpus(
        generate_fn=generate,
        validate_fn=lambda r: False,
        target_n=10,
        max_attempts=5,
    )
    assert accepted == []
    assert len(rejected) == 5


def test_gated_corpus_skips_none() -> None:
    state = {"n": 0}

    def generate():
        state["n"] += 1
        if state["n"] < 3:
            return None
        return {"v": state["n"]}

    accepted, rejected = build_gated_corpus(
        generate_fn=generate,
        validate_fn=lambda r: True,
        target_n=1,
        max_attempts=10,
    )
    assert len(accepted) == 1
    assert rejected == []


def test_a_validator_error_is_reported_once() -> None:
    reports = []

    def validate(row):
        raise ValueError("broken validator")

    build_gated_corpus(
        generate_fn=lambda: {"v": 1},
        validate_fn=validate,
        target_n=1,
        max_attempts=1,
        on_reject=lambda row, exc: reports.append((row.get("_validate_error"), type(exc).__name__)),
    )
    assert reports == [("broken validator", "ValueError")]


def test_a_generate_error_reaches_on_reject_as_it_is_recorded() -> None:
    reports = []

    def generate():
        raise RuntimeError("no candidate")

    _, rejected = build_gated_corpus(
        generate_fn=generate,
        validate_fn=lambda r: True,
        target_n=1,
        max_attempts=1,
        on_reject=lambda row, exc: reports.append(row),
    )
    assert reports == rejected == [{"error": "no candidate", "_generate_failed": True}]


def test_each_accepted_row_is_handed_over_before_the_next_candidate() -> None:
    handed = []
    state = {"n": 0}

    def generate():
        # The previous candidate is already out by the time the next is asked for.
        assert len(handed) == state["n"]
        state["n"] += 1
        return {"v": state["n"]}

    accepted, _ = build_gated_corpus(
        generate_fn=generate,
        validate_fn=lambda r: True,
        target_n=3,
        max_attempts=10,
        on_accept=handed.append,
    )
    assert handed == accepted == [{"v": 1}, {"v": 2}, {"v": 3}]


def test_a_duplicate_is_not_validated_and_not_counted_toward_the_target() -> None:
    validated = []
    rows = iter([{"v": 1}, {"v": 1}, {"v": 2}])
    seen = set()

    def is_duplicate(row):
        if row["v"] in seen:
            return True
        seen.add(row["v"])
        return False

    def validate(row):
        validated.append(row["v"])
        return True

    accepted, rejected = build_gated_corpus(
        generate_fn=lambda: next(rows),
        validate_fn=validate,
        target_n=2,
        max_attempts=10,
        is_duplicate=is_duplicate,
    )
    assert accepted == [{"v": 1}, {"v": 2}]
    assert rejected == []
    assert validated == [1, 2]


def test_progress_is_reported_after_every_try() -> None:
    seen = []
    outcomes = iter([None, {"ok": True}, {"ok": False}, {"ok": True}])

    build_gated_corpus(
        generate_fn=lambda: next(outcomes),
        validate_fn=lambda r: r["ok"],
        target_n=2,
        max_attempts=10,
        on_progress=lambda tries, accepted, rejected: seen.append((tries, accepted, rejected)),
    )
    assert seen == [(1, 0, 0), (2, 1, 0), (3, 1, 1), (4, 2, 1)]


def test_an_exhausted_generator_ends_the_loop_without_a_reject() -> None:
    from maatml.data.gated import GeneratorExhausted

    rows = iter([{"v": 1}, {"v": 2}])
    seen = []

    def generate():
        row = next(rows, None)
        if row is None:
            raise GeneratorExhausted
        return row

    accepted, rejected = build_gated_corpus(
        generate_fn=generate,
        validate_fn=lambda r: True,
        target_n=10,
        max_attempts=100,
        on_progress=lambda tries, accepted, rejected: seen.append(tries),
    )
    assert accepted == [{"v": 1}, {"v": 2}]
    assert rejected == []
    # The try that found nothing left is not a try.
    assert seen == [1, 2]
