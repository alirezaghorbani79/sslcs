"""Source roles (``sslcs.place``): customer messages placed into skills written from guidelines."""

import json
from pathlib import Path

import pytest

from sslcs import induce, place, procedures
from sslcs.application.teacher import Teacher
from sslcs.config import Settings
from sslcs.procedures import RunProcedures
from tests import test_induce_abcd
from tests.application.induction.world import WorldTeacher
from tests.fakes import FunctionTeacherBackend
from tests.test_induce_abcd import COMMON, GUIDE

backend = test_induce_abcd.backend
"""The fake ABCD corpus, catalog, guidelines and scripted teacher of the induction tests."""

BASE = ["--catalog", "--policy", "--imagine", "2", "--name", "abcd-guidelines-n9-s0"]
"""A guidelines-only base: two imagined requests, so only cancel_order and track_refund exist."""


@pytest.fixture
def world(backend: FunctionTeacherBackend, monkeypatch: pytest.MonkeyPatch) -> WorldTeacher:
    def fake_teacher(settings: Settings) -> Teacher:
        return Teacher(backend)

    monkeypatch.setattr(place, "build_teacher", fake_teacher)
    assert induce.main([*COMMON, *BASE]) == 0
    handler = backend.handler
    assert isinstance(handler, WorldTeacher)
    return handler


def _run(tmp_path: Path, name: str) -> Path:
    return tmp_path / "runs_dir" / "induction" / name


def test_real_messages_route_to_guideline_skills_and_found_the_missing_one(
    world: WorldTeacher,
    backend: FunctionTeacherBackend,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert place.main(["--base", "abcd-guidelines-n9-s0"]) == 0
    run = _run(tmp_path, "abcd-place-real-n9-s0")
    report = place.PlacementReport.model_validate_json((run / "placement.json").read_text())
    assert (report.base_run, report.messages, report.n) == ("abcd-guidelines-n9-s0", "real", 9)
    assert sorted(report.placed) == ["cancel_order", "track_refund"]
    assert sorted(report.new_skills) == ["reset_password"]  # no guideline skill served it
    placed = sum(len(ids) for ids in report.placed.values())
    assert placed + len(report.new_skills["reset_password"]) == 9
    assert not report.failed
    assert not report.unassigned
    config = json.loads((run / "config.json").read_text())
    assert (config["placed"], config["base_run"], config["imagined"]) == (
        "real",
        "abcd-guidelines-n9-s0",
        2,
    )
    skills = sorted(p.stem for p in (run / "skills").glob("*.yaml"))
    assert skills == ["cancel_order", "reset_password", "track_refund"]
    cancel = (run / "skills" / "cancel_order.yaml").read_text()
    assert all(i in cancel for i in report.placed["cancel_order"])  # routing evidence
    assert "imagined-001" in cancel  # the base evidence is kept
    induction = json.loads((run / "induction.json").read_text())
    real = [t for t in induction["used_tickets"] if not t.startswith("imagined-")]
    assert len(real) == 9
    assert any(k.startswith("placement/place_messages") for k in induction["teacher_usage"])
    placing = [r for r in backend.requests if r.task == "place_messages"]
    assert len(placing) == 1
    assert "written from the company's written guidelines" in placing[0].system
    writes = [r for r in backend.requests if r.task == "write_skill"]
    assert GUIDE in writes[-1].prompt  # the new skill is written with the guidelines
    for request in backend.requests:
        assert "SECRET" not in request.system + request.prompt  # never a label
    out = capsys.readouterr().out
    assert f"{placed} into 2 existing skills; {9 - placed} found 1 new skills" in out
    assert place.main(["--base", "abcd-guidelines-n9-s0"]) == 0
    assert "done already" in capsys.readouterr().out
    (run / "skills" / "stale.yaml").write_text("left over from an earlier attempt")
    assert place.main(["--base", "abcd-guidelines-n9-s0", "--force"]) == 0
    assert not (run / "skills" / "stale.yaml").exists()  # redone from scratch


def test_the_placed_run_is_checked_like_any_other(
    world: WorldTeacher, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert place.main(["--base", "abcd-guidelines-n9-s0"]) == 0
    assert procedures.main(["--runs", "abcd-place-*", "--setup", "emb"]) == 0
    result = RunProcedures.model_validate_json(
        (_run(tmp_path, "abcd-place-real-n9-s0") / "procedures-emb.json").read_text()
    )
    assert result.tickets == 18
    assert result.library.complete == 1.0
    assert result.reference.tasks == 18  # built from the nine real messages, as for the others


def test_the_imagined_control_places_an_independent_imagined_set(
    world: WorldTeacher, backend: FunctionTeacherBackend, tmp_path: Path
) -> None:
    assert place.main(["--base", "abcd-guidelines-n9-s0", "--messages", "imagined"]) == 0
    run = _run(tmp_path, "abcd-place-imagined-n9-s0")
    report = place.PlacementReport.model_validate_json((run / "placement.json").read_text())
    assert report.messages == "imagined"
    assert report.n == 9
    ids = [i for members in report.placed.values() for i in members]
    ids += [i for members in report.new_skills.values() for i in members]
    assert ids
    assert all(i.startswith(place.EXTRA_PREFIX) for i in ids)
    imagining = [r.prompt for r in backend.requests if r.task == "imagine_requests"]
    assert "independent set number 101" in imagining[-1]
    induction = json.loads((run / "induction.json").read_text())
    requests = [r["ticket_id"] for r in induction["requests"]]
    assert "imagined-001" in requests
    assert f"{place.EXTRA_PREFIX}001" in requests
    assert not [t for t in induction["used_tickets"] if t.startswith("abcd")]  # nothing real


def test_a_new_skill_that_stays_invalid_is_recorded(world: WorldTeacher, tmp_path: Path) -> None:
    world.always_invalid = {"reset_password"}
    assert place.main(["--base", "abcd-guidelines-n9-s0", "--name", "p-n9-s0"]) == 0
    report = place.PlacementReport.model_validate_json(
        (_run(tmp_path, "p-n9-s0") / "placement.json").read_text()
    )
    assert sorted(report.failed) == ["reset_password"]
    assert not report.new_skills
    assert not (_run(tmp_path, "p-n9-s0") / "skills" / "reset_password.yaml").exists()


def test_only_a_guidelines_only_run_can_be_a_base(world: WorldTeacher) -> None:
    assert induce.main([*COMMON, "--catalog", "--name", "abcd-tickets-n9-s0"]) == 0
    with pytest.raises(ValueError, match="pass --name"):
        place.main(["--base", "abcd-tickets-n9-s0"])
    with pytest.raises(ValueError, match="not a guidelines-only run"):
        place.main(["--base", "abcd-tickets-n9-s0", "--name", "x-n9-s0"])
    with pytest.raises(ValueError, match="not an induction run"):
        place.main(["--base", "abcd-guidelines-n9-s9", "--name", "y-n9-s0"])
