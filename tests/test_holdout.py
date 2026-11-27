"""Incomplete and wrong guidelines through induction, placement and the check."""

import json
from pathlib import Path

import pytest

from sslcs import induce, place, procedures
from sslcs.adapters.datasets import abcd
from sslcs.application.teacher import Teacher
from sslcs.config import Settings
from sslcs.procedures import RunProcedures
from tests import test_induce_abcd
from tests.fakes import FunctionTeacherBackend
from tests.test_induce_abcd import COMMON, GUIDE

backend = test_induce_abcd.backend
"""The fake ABCD corpus, catalog, guidelines and scripted teacher of the induction tests."""

REMOVED = frozenset({"SECRET_INTENT_CANCEL"})


@pytest.fixture
def holdout(backend: FunctionTeacherBackend, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Guidelines that name the holdout they were rendered with; the calls are recorded."""
    calls: list[str] = []

    def partial_guidelines(
        directory: Path, *, holdout: float = 0.0, seed: int = 0, corrupt: float = 0.0
    ) -> str:
        if corrupt:
            calls.append(f"wrong {corrupt}/{seed}")
            return f"{GUIDE} (procedures made wrong: {corrupt} at seed {seed})"
        calls.append(f"{holdout}/{seed}")
        return f"{GUIDE} (procedures removed: {holdout} at seed {seed})"

    def removed(directory: Path, holdout: float, seed: int) -> frozenset[str]:
        return REMOVED

    def fake_teacher(settings: Settings) -> Teacher:
        return Teacher(backend)

    monkeypatch.setattr(abcd, "guidelines", partial_guidelines)
    monkeypatch.setattr(abcd, "held_out", removed)
    monkeypatch.setattr(place, "build_teacher", fake_teacher)
    return calls


def _run(tmp_path: Path, name: str) -> Path:
    return tmp_path / "runs_dir" / "induction" / name


def _procedures(tmp_path: Path, name: str) -> RunProcedures:
    path = _run(tmp_path, name) / "procedures-emb.json"
    return RunProcedures.model_validate_json(path.read_text())


def test_the_partial_guidelines_reach_every_prompt_and_the_record(
    holdout: list[str], backend: FunctionTeacherBackend, tmp_path: Path
) -> None:
    args = ["--catalog", "--policy", "--guidelines-holdout", "0.5", "--seed", "2"]
    assert induce.main([*COMMON, *args, "--name", "abcd-h-s2"]) == 0
    assert holdout == ["0.5/2"]
    config = json.loads((_run(tmp_path, "abcd-h-s2") / "config.json").read_text())
    assert config["guidelines_holdout"] == 0.5
    writes = [r.prompt for r in backend.requests if r.task == "write_skill"]
    assert writes
    assert all("(procedures removed: 0.5 at seed 2)" in p for p in writes)
    summary = (_run(tmp_path, "abcd-h-s2") / "summary.md").read_text()
    assert "50% of the documented procedures removed" in summary


def test_a_placement_uses_the_partial_guidelines_of_its_base(
    holdout: list[str], tmp_path: Path
) -> None:
    base = ["--catalog", "--policy", "--imagine", "2", "--guidelines-holdout", "0.5"]
    assert induce.main([*COMMON, *base, "--name", "abcd-guidelines-n9-s0"]) == 0
    assert place.main(["--base", "abcd-guidelines-n9-s0"]) == 0
    assert holdout == ["0.5/0", "0.5/0"]
    config = json.loads((_run(tmp_path, "abcd-place-real-n9-s0") / "config.json").read_text())
    assert config["guidelines_holdout"] == 0.5


def test_the_check_reports_kept_and_removed_procedures(
    holdout: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    held = ["--catalog", "--policy", "--guidelines-holdout", "0.5", "--name", "abcd-h-s0"]
    assert induce.main([*COMMON, *held]) == 0
    assert induce.main([*COMMON, "--catalog", "--policy", "--name", "abcd-f-s0"]) == 0
    assert procedures.main(["--runs", "abcd-*", "--setup", "emb"]) == 0
    partial = _procedures(tmp_path, "abcd-h-s0")
    assert sorted(partial.parts) == ["held_out", "kept", "reference_held_out", "reference_kept"]
    assert partial.parts["held_out"].tasks + partial.parts["kept"].tasks == partial.tickets
    assert partial.parts["held_out"].tasks == 6  # the dev tickets of the removed intent
    assert not _procedures(tmp_path, "abcd-f-s0").parts  # full guidelines: no split by default
    out = capsys.readouterr().out
    assert "## Kept and removed procedures" in out
    assert "| `abcd-h` | 1 |" in out
    # the full-guidelines run scored on the same removed intents, for a paired comparison
    assert procedures.main(["--runs", "abcd-f-*", "--setup", "emb", "--holdout", "0.5"]) == 0
    assert _procedures(tmp_path, "abcd-f-s0").parts["held_out"].tasks == 6
    with pytest.raises(ValueError, match=r"induced with holdout 0\.5, not 0\.3"):
        procedures.main(["--runs", "abcd-h-*", "--setup", "emb", "--holdout", "0.3"])


def test_a_holdout_needs_the_guidelines_and_a_proper_share(holdout: list[str]) -> None:
    with pytest.raises(SystemExit):
        induce.main([*COMMON, "--catalog", "--guidelines-holdout", "0.5"])
    with pytest.raises(SystemExit):
        induce.main([*COMMON, "--catalog", "--policy", "--guidelines-holdout", "1.0"])
    assert holdout == []


def test_wrong_guidelines_reach_the_prompts_and_the_check_splits_by_them(
    holdout: list[str], backend: FunctionTeacherBackend, tmp_path: Path
) -> None:
    wrong = ["--catalog", "--policy", "--guidelines-corrupt", "0.5", "--seed", "2"]
    assert induce.main([*COMMON, *wrong, "--name", "abcd-c-s2"]) == 0
    assert holdout == ["wrong 0.5/2"]
    run = _run(tmp_path, "abcd-c-s2")
    config = json.loads((run / "config.json").read_text())
    assert (config["guidelines_corrupt"], config["guidelines_holdout"]) == (0.5, 0.0)
    assert "50% of the documented procedures made wrong" in (run / "summary.md").read_text()
    assert any("procedures made wrong: 0.5" in r.system + r.prompt for r in backend.requests)
    assert procedures.main(["--runs", "abcd-c-*", "--setup", "emb"]) == 0
    assert _procedures(tmp_path, "abcd-c-s2").parts["held_out"].tasks == 6
    with pytest.raises(SystemExit):
        induce.main([*COMMON, *wrong, "--guidelines-holdout", "0.5"])
    with pytest.raises(SystemExit):
        induce.main([*COMMON, "--catalog", "--guidelines-corrupt", "0.5"])
