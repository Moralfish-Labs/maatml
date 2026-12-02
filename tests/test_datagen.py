"""Datagen gating and data-safety: fail-closed validator, no seed truncation."""

from __future__ import annotations

import pytest

from maatml.config import ModelDefinition
from maatml.data import datagen as datagen_mod
from maatml.data.datagen import DatagenConfigError, _default_validate_fn, run_datagen
from maatml.registry import GENERATORS
from maatml.utils.io import iter_jsonl, write_jsonl_atomic


def _md(tmp_path, *, evaluation=None, generator="dummy_gen"):
    md = ModelDefinition(
        name="t",
        model_id="t",
        dataset={"generator": generator, "seed_samples": "seeds.jsonl"},
        evaluation=evaluation or {},
    )
    object.__setattr__(md, "model_dir", tmp_path)
    return md


def _register_dummy_generator(name="dummy_gen"):
    def _factory(model_def, *, seed=0):
        state = {"n": 0}

        def _gen():
            state["n"] += 1
            return {
                "request": f"r{state['n']}",
                "target": {"x": state["n"]},
                "sample_id": f"s{state['n']}",
            }

        return _gen

    GENERATORS.register(name, _factory, source="test")


# --- _default_validate_fn (G1 fail-closed, G6 unresolvable) ------------------


def test_missing_validator_raises_fail_closed():
    md = ModelDefinition(name="t", model_id="t")
    with pytest.raises(DatagenConfigError):
        _default_validate_fn(md)


def test_missing_validator_allow_ungated_returns_accept_all():
    md = ModelDefinition(name="t", model_id="t")
    fn = _default_validate_fn(md, allow_ungated=True)
    assert fn({"anything": 1}) is True


def test_unresolvable_validator_raises_even_with_allow_ungated():
    md = ModelDefinition(name="t", model_id="t", evaluation={"validator": "nope_missing"})
    with pytest.raises(DatagenConfigError) as exc:
        _default_validate_fn(md)
    assert "nope_missing" in str(exc.value)
    # allow_ungated must NOT bypass a set-but-unresolvable validator
    with pytest.raises(DatagenConfigError):
        _default_validate_fn(md, allow_ungated=True)


def test_datagen_config_error_is_value_error():
    assert issubclass(DatagenConfigError, ValueError)


# --- run_datagen fail-closed ------------------------------------------------


def test_run_datagen_fails_closed_before_generating(tmp_path):
    _register_dummy_generator()
    md = _md(tmp_path, evaluation={})  # no validator
    with pytest.raises(DatagenConfigError):
        run_datagen(md, target=1, max_attempts=3)


# --- D2: no seed truncation on zero-accept ----------------------------------


def test_no_truncation_when_nothing_accepted(tmp_path, monkeypatch):
    _register_dummy_generator()
    seed = tmp_path / "seeds.jsonl"
    write_jsonl_atomic(seed, [{"keep": 1}, {"keep": 2}])
    monkeypatch.setattr(datagen_mod, "_default_validate_fn", lambda md, **k: lambda r: False)

    md = _md(tmp_path, evaluation={})
    result = run_datagen(md, target=1, append=False, max_attempts=3)

    assert result["seed_written"] is False
    assert result["protected_existing"] is True
    assert list(iter_jsonl(seed)) == [{"keep": 1}, {"keep": 2}]  # untouched


def test_accepted_rows_written_and_gated_card(tmp_path, monkeypatch):
    _register_dummy_generator()
    monkeypatch.setattr(datagen_mod, "_default_validate_fn", lambda md, **k: lambda r: True)

    md = _md(tmp_path, evaluation={"validator": "some_validator"})
    result = run_datagen(md, target=2, append=False, max_attempts=10)

    assert result["seed_written"] is True
    assert result["gated"] is True
    assert result["accepted"] == 2
    assert len(list(iter_jsonl(tmp_path / "seeds.jsonl"))) == 2
    card = (tmp_path / "seeds.datagen_card.md").read_text()
    assert "status: GATED" in card


def test_ungated_run_marks_card_ungated(tmp_path):
    _register_dummy_generator()
    md = _md(tmp_path, evaluation={})
    result = run_datagen(md, target=2, append=False, allow_ungated=True, max_attempts=10)

    assert result["gated"] is False
    assert result["validator"] is None
    card = (tmp_path / "seeds.datagen_card.md").read_text()
    assert "UNGATED" in card


# --- write_jsonl_atomic ------------------------------------------------------


def test_atomic_write_roundtrip_no_temp_left(tmp_path):
    dest = tmp_path / "a.jsonl"
    write_jsonl_atomic(dest, [{"x": 1}, {"y": 2}])
    assert list(iter_jsonl(dest)) == [{"x": 1}, {"y": 2}]
    leftovers = [p.name for p in tmp_path.iterdir() if p.suffix == ".tmp"]
    assert leftovers == []


def test_atomic_write_preserves_original_on_failure(tmp_path):
    dest = tmp_path / "a.jsonl"
    write_jsonl_atomic(dest, [{"orig": 1}])

    def _rows():
        yield {"ok": 1}
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        write_jsonl_atomic(dest, _rows())
    assert list(iter_jsonl(dest)) == [{"orig": 1}]  # unchanged
    assert [p.name for p in tmp_path.iterdir() if p.suffix == ".tmp"] == []


# --- append dedup / stale reports / teacher failures -------------------------


def test_stale_reject_report_is_removed_when_nothing_is_rejected(tmp_path, monkeypatch):
    _register_dummy_generator()
    md = _md(tmp_path, evaluation={"validator": "some_validator"})

    monkeypatch.setattr(datagen_mod, "_default_validate_fn", lambda md, **k: lambda r: False)
    run_datagen(md, target=1, append=False, max_attempts=3)
    reject_path = tmp_path / "seeds.datagen_rejected.jsonl"
    assert reject_path.is_file()

    monkeypatch.setattr(datagen_mod, "_default_validate_fn", lambda md, **k: lambda r: True)
    result = run_datagen(md, target=1, append=False, max_attempts=3)
    assert result["reject_path"] is None
    assert not reject_path.exists(), "a previous run's rejects must not linger"


def test_teacher_failures_are_counted_and_abort_after_k(tmp_path):
    from maatml.data.gated import GenerationAbort

    class _DeadTeacher:
        def propose_json_row(self, system, user, **kwargs):
            raise RuntimeError("connection refused")

    stats = {"failures": 0, "consecutive": 0, "malformed": 0, "first_error": None}
    md = _md(tmp_path)
    gen = datagen_mod._teacher_generate_fn(
        md, _DeadTeacher(), seed=0, stats=stats, max_consecutive_failures=3
    )
    assert gen() is None
    assert gen() is None
    with pytest.raises(GenerationAbort, match="connection refused"):
        gen()
    assert stats["failures"] == 3
    assert stats["first_error"].startswith("RuntimeError")


def test_teacher_rows_get_per_row_family(tmp_path):
    class _Teacher:
        def propose_json_row(self, system, user, **kwargs):
            return {"request": "r", "target": {"x": 1}}

    stats = {"failures": 0, "consecutive": 0, "malformed": 0, "first_error": None}
    gen = datagen_mod._teacher_generate_fn(_md(tmp_path), _Teacher(), seed=7, stats=stats)
    row = gen()
    assert row["family"] == row["sample_id"] == "teacher-7-1"


# --- rows reach disk as they are accepted; a stopped run can resume ----------


def _register_stopping_generator(name, *, stop_after, received=None):
    """Proposes s1, s2, ... and stops the run after ``stop_after`` rows."""
    from maatml.data.gated import GenerationAbort

    def _factory(model_def, *, seed=0, existing_ids=frozenset()):
        if received is not None:
            received.append(set(existing_ids))
        state = {"n": 0}

        def _gen():
            state["n"] += 1
            while f"s{state['n']}" in existing_ids:
                state["n"] += 1
            if stop_after is not None and state["n"] > stop_after:
                raise GenerationAbort("the endpoint went away")
            n = state["n"]
            return {"request": f"r{n}", "target": {"x": n}, "sample_id": f"s{n}"}

        return _gen

    GENERATORS.register(name, _factory, source="test")


def _accept_all(monkeypatch):
    monkeypatch.setattr(datagen_mod, "_default_validate_fn", lambda md, **k: lambda r: True)


def test_accepted_rows_are_on_disk_when_the_run_stops(tmp_path, monkeypatch):
    from maatml.data.gated import GenerationAbort

    _register_stopping_generator("stops_gen", stop_after=3)
    _accept_all(monkeypatch)
    seed = tmp_path / "seeds.jsonl"
    write_jsonl_atomic(seed, [{"keep": 1}])
    md = _md(tmp_path, evaluation={"validator": "v"}, generator="stops_gen")

    with pytest.raises(GenerationAbort):
        run_datagen(md, target=10, append=False, max_attempts=50)

    partial = tmp_path / "seeds.datagen_partial.jsonl"
    assert [r["sample_id"] for r in iter_jsonl(partial)] == ["s1", "s2", "s3"]
    # The seed file is only replaced by a run that finishes.
    assert list(iter_jsonl(seed)) == [{"keep": 1}]
    card = (tmp_path / "seeds.datagen_card.md").read_text()
    assert "run: stopped" in card and "GenerationAbort" in card
    assert "kept: 3" in card and "--resume" in card


def test_an_interrupt_keeps_the_rows_and_propagates(tmp_path, monkeypatch):
    def _factory(model_def, *, seed=0):
        state = {"n": 0}

        def _gen():
            state["n"] += 1
            if state["n"] == 3:
                raise KeyboardInterrupt
            return {"request": "r", "target": {"x": state["n"]}, "sample_id": f"k{state['n']}"}

        return _gen

    GENERATORS.register("interrupted_gen", _factory, source="test")
    _accept_all(monkeypatch)
    md = _md(tmp_path, evaluation={"validator": "v"}, generator="interrupted_gen")
    with pytest.raises(KeyboardInterrupt):
        run_datagen(md, target=10, append=False, max_attempts=50)
    assert len(list(iter_jsonl(tmp_path / "seeds.datagen_partial.jsonl"))) == 2
    assert "KeyboardInterrupt" in (tmp_path / "seeds.datagen_card.md").read_text()


def test_rejects_are_on_disk_when_the_run_stops(tmp_path, monkeypatch):
    from maatml.data.gated import GenerationAbort

    _register_stopping_generator("stops_reject_gen", stop_after=2)
    monkeypatch.setattr(datagen_mod, "_default_validate_fn", lambda md, **k: lambda r: False)
    md = _md(tmp_path, evaluation={"validator": "v"}, generator="stops_reject_gen")
    with pytest.raises(GenerationAbort):
        run_datagen(md, target=10, append=False, max_attempts=50)
    rejects = tmp_path / "seeds.datagen_rejected.jsonl"
    assert [r["sample_id"] for r in iter_jsonl(rejects)] == ["s1", "s2"]


def test_a_stopped_runs_rows_are_not_overwritten_without_resume(tmp_path, monkeypatch):
    from maatml.data.gated import GenerationAbort

    _register_stopping_generator("refuse_gen", stop_after=2)
    _accept_all(monkeypatch)
    md = _md(tmp_path, evaluation={"validator": "v"}, generator="refuse_gen")
    with pytest.raises(GenerationAbort):
        run_datagen(md, target=10, append=False, max_attempts=50)

    with pytest.raises(DatagenConfigError, match="--resume"):
        run_datagen(md, target=10, append=False, max_attempts=50)
    assert len(list(iter_jsonl(tmp_path / "seeds.datagen_partial.jsonl"))) == 2


def test_resume_continues_where_the_stopped_run_left_off(tmp_path, monkeypatch):
    from maatml.data.gated import GenerationAbort

    received: list[set] = []
    _register_stopping_generator("resume_gen", stop_after=2, received=received)
    _accept_all(monkeypatch)
    md = _md(tmp_path, evaluation={"validator": "v"}, generator="resume_gen")
    with pytest.raises(GenerationAbort):
        run_datagen(md, target=4, append=False, max_attempts=50)

    _register_stopping_generator("resume_gen", stop_after=None, received=received)
    result = run_datagen(md, target=4, append=False, max_attempts=50, resume=True)

    # The generator is told which rows exist, so it does not make them again.
    assert received == [set(), {"s1", "s2"}]
    assert result["resumed"] == 2 and result["accepted"] == 4 and result["duplicates"] == 0
    ids = [r["sample_id"] for r in iter_jsonl(tmp_path / "seeds.jsonl")]
    assert ids == ["s1", "s2", "s3", "s4"]
    assert not (tmp_path / "seeds.datagen_partial.jsonl").exists()
    assert "resumed: 2" in (tmp_path / "seeds.datagen_card.md").read_text()


def test_resume_tells_the_generator_what_the_stopped_run_rejected(tmp_path, monkeypatch):
    from maatml.data.gated import GenerationAbort

    told = []

    def _factory(model_def, *, seed=0, existing_ids=frozenset(), rejected_ids=frozenset()):
        told.append((set(existing_ids), set(rejected_ids)))
        made = iter(n for n in range(1, 50) if f"s{n}" not in existing_ids | rejected_ids)

        def _gen():
            n = next(made)
            if len(told) == 1 and n > 4:
                raise GenerationAbort("stopped")
            return {"request": "bad" if n % 2 else "good", "target": {"x": n}, "sample_id": f"s{n}"}

        return _gen

    GENERATORS.register("rejected_ids_gen", _factory, source="test")
    monkeypatch.setattr(
        datagen_mod, "_default_validate_fn", lambda md, **k: lambda r: r["request"] == "good"
    )
    md = _md(tmp_path, evaluation={"validator": "v"}, generator="rejected_ids_gen")
    with pytest.raises(GenerationAbort):
        run_datagen(md, target=3, append=False, max_attempts=50)
    result = run_datagen(md, target=3, append=False, max_attempts=50, resume=True)

    assert told == [(set(), set()), ({"s2", "s4"}, {"s1", "s3"})]
    assert result["tries"] == 2  # s5 rejected, s6 accepted: nothing judged twice
    rejected = [r["sample_id"] for r in iter_jsonl(tmp_path / "seeds.datagen_rejected.jsonl")]
    assert rejected == ["s1", "s3", "s5"]


def test_resume_judges_the_kept_rows_again(tmp_path, monkeypatch):
    _register_stopping_generator("rejudge_gen", stop_after=None)
    partial = tmp_path / "seeds.datagen_partial.jsonl"
    write_jsonl_atomic(
        partial,
        [
            {"request": "r1", "target": {"x": 1}, "sample_id": "s1"},
            {"request": "bad", "target": {"x": 0}, "sample_id": "old-bad"},
        ],
    )
    monkeypatch.setattr(
        datagen_mod, "_default_validate_fn", lambda md, **k: lambda r: r["request"] != "bad"
    )
    md = _md(tmp_path, evaluation={"validator": "v"}, generator="rejudge_gen")
    result = run_datagen(md, target=2, append=False, max_attempts=50, resume=True)

    assert result["resumed"] == 1 and result["rejected"] == 1
    assert [r["sample_id"] for r in iter_jsonl(tmp_path / "seeds.jsonl")] == ["s1", "s2"]
    rejects = list(iter_jsonl(tmp_path / "seeds.datagen_rejected.jsonl"))
    assert [r["sample_id"] for r in rejects] == ["old-bad"]


def test_target_counts_new_rows_when_appending(tmp_path, monkeypatch):
    _register_dummy_generator()
    _accept_all(monkeypatch)
    md = _md(tmp_path, evaluation={"validator": "some_validator"})
    run_datagen(md, target=2, append=False, max_attempts=10)

    second = run_datagen(md, target=2, append=True, max_attempts=10)
    ids = [r["sample_id"] for r in iter_jsonl(tmp_path / "seeds.jsonl")]
    assert second["duplicates"] == 2 and second["accepted"] == 2
    assert ids == ["s1", "s2", "s3", "s4"]


def test_progress_lines_say_how_far_and_how_long(tmp_path, monkeypatch):
    import io

    from rich.console import Console

    _register_dummy_generator()
    _accept_all(monkeypatch)
    out = io.StringIO()
    monkeypatch.setattr(datagen_mod, "console", Console(file=out, width=200, no_color=True))
    ticks = iter(float(t) for t in range(0, 1000, 10))
    md = _md(tmp_path, evaluation={"validator": "some_validator"})
    run_datagen(
        md,
        target=6,
        append=False,
        max_attempts=10,
        progress_interval_s=25.0,
        clock=lambda: next(ticks),
    )
    lines = [line for line in out.getvalue().splitlines() if line.startswith("datagen")]
    # Ten seconds a try: the first try, then every third, then the last.
    assert lines[0] == (
        "datagen 1/6 accepted  0 rejected  0 duplicates  1 tried  10.0s a try  ~1m left"
    )
    assert [line.split()[1] for line in lines] == ["1/6", "4/6", "6/6"]
    assert "left" not in lines[-1]


def test_resume_drops_a_last_row_the_stop_cut_short(tmp_path, monkeypatch):
    _register_stopping_generator("cut_gen", stop_after=None)
    _accept_all(monkeypatch)
    partial = tmp_path / "seeds.datagen_partial.jsonl"
    partial.write_text(
        '{"request": "r1", "sample_id": "s1", "target": {"x": 1}}\n{"request": "r2", "sam',
        encoding="utf-8",
    )
    md = _md(tmp_path, evaluation={"validator": "v"}, generator="cut_gen")
    result = run_datagen(md, target=3, append=False, max_attempts=50, resume=True)
    assert result["resumed"] == 1
    ids = [r["sample_id"] for r in iter_jsonl(tmp_path / "seeds.jsonl")]
    assert ids == ["s1", "s2", "s3"]


# --- a generator that runs out of candidates ---------------------------------


def _register_finite_generator(name, count):
    from maatml.data.gated import GeneratorExhausted

    def _factory(model_def, *, seed=0):
        state = {"n": 0}

        def _gen():
            if state["n"] >= count:
                raise GeneratorExhausted
            state["n"] += 1
            n = state["n"]
            return {"request": f"r{n}", "target": {"x": n}, "sample_id": f"f{n}"}

        _gen.remaining = lambda: count - state["n"]
        return _gen

    GENERATORS.register(name, _factory, source="test")


def test_an_exhausted_generator_finishes_the_run(tmp_path, monkeypatch):
    _register_finite_generator("finite_gen", 3)
    monkeypatch.setattr(datagen_mod, "_default_validate_fn", lambda md, **k: lambda r: True)
    md = _md(tmp_path, evaluation={"validator": "v"}, generator="finite_gen")
    result = run_datagen(md, target=10, append=False)

    # It stops at the last candidate instead of asking 200 times.
    assert result["tries"] == 3 and result["accepted"] == 3 and result["exhausted"] is True
    assert [r["sample_id"] for r in iter_jsonl(tmp_path / "seeds.jsonl")] == ["f1", "f2", "f3"]
    assert not (tmp_path / "seeds.datagen_partial.jsonl").exists()
    card = (tmp_path / "seeds.datagen_card.md").read_text()
    assert "run: complete" in card and "generator_exhausted: True" in card


def test_time_left_counts_only_the_candidates_the_generator_has(tmp_path, monkeypatch):
    import io

    from rich.console import Console

    _register_finite_generator("finite_eta_gen", 4)
    monkeypatch.setattr(datagen_mod, "_default_validate_fn", lambda md, **k: lambda r: True)
    out = io.StringIO()
    monkeypatch.setattr(datagen_mod, "console", Console(file=out, width=200, no_color=True))
    ticks = iter(float(t) for t in range(0, 6000, 60))
    md = _md(tmp_path, evaluation={"validator": "v"}, generator="finite_eta_gen")
    run_datagen(md, target=10, append=False, clock=lambda: next(ticks))

    first = [line for line in out.getvalue().splitlines() if line.startswith("datagen")][0]
    # A minute a try with three candidates left: three minutes, not the nine the
    # target alone would suggest.
    assert first.endswith("60.0s a try  ~3m left")
