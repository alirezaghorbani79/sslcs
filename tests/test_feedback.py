from pathlib import Path

import pytest

from sslcs import feedback, induce
from sslcs.adapters.datasets import bitext
from sslcs.application.routing import RouterConfig
from sslcs.application.routing_setup import RoutingSetup
from sslcs.application.teacher import Teacher
from sslcs.config import Settings
from sslcs.eval.data import LabeledTicket
from tests.application.induction.world import VOCABULARY, WorldTeacher, labeled_items
from tests.fakes import FunctionTeacherBackend, KeywordEmbedder

RUN = "sweep-n9-s2"
EVIDENCE = RoutingSetup(
    name="evidence",
    embed_model="keyword",
    router=RouterConfig(top_k=3, max_exemplars=50),
    route_threshold=0.5,
)


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """A finished induction run made with fakes, its password skill removed; returns runs_dir."""

    def fake_load(directory: Path) -> list[LabeledTicket]:
        return labeled_items()

    def fake_teacher(settings: Settings) -> Teacher:
        return Teacher(FunctionTeacherBackend(WorldTeacher()))

    def fake_embedder(settings: Settings | RoutingSetup) -> KeywordEmbedder:
        return KeywordEmbedder(VOCABULARY)

    monkeypatch.setattr(bitext, "load", fake_load)
    monkeypatch.setattr(induce, "build_teacher", fake_teacher)
    monkeypatch.setattr(induce, "build_embedder", fake_embedder)
    monkeypatch.setattr(feedback, "build_teacher", fake_teacher)
    monkeypatch.setattr(feedback, "build_route_embedder", fake_embedder)
    monkeypatch.setattr(feedback, "EMBEDDING_SETUPS", {"evidence": EVIDENCE})
    for name in ("RUNS_DIR", "SPLITS_DIR", "DATA_DIR"):
        monkeypatch.setenv(f"SSLCS_{name}", str(tmp_path / name.lower()))
    common = ["--gap-pool", "20", "--gap-sample", "10", "--threshold", "0.8"]
    assert induce.main(["--n", "9", "--seed", "2", "--name", RUN, *common]) == 0
    skills = tmp_path / "runs_dir" / "induction" / RUN / "skills"
    for path in skills.glob("*password*.yaml"):
        path.unlink()
    return tmp_path / "runs_dir"


def _main(*extra: str) -> int:
    args = ["--run", RUN, "--name", "fb", "--rounds", "2", "--batch", "6", "--regression", "10"]
    return feedback.main([*args, "--setup", "evidence", *extra])


def _run(runs: Path) -> feedback.FeedbackRun:
    return feedback.FeedbackRun.model_validate_json((runs / "feedback/fb/rounds.json").read_text())


def test_the_loop_adds_the_missing_skill_and_lowers_the_dev_error(runs: Path) -> None:
    assert _main() == 0
    run = _run(runs)
    start, *later = run.rounds
    assert start.report is None
    assert start.dev_error > 0  # password tickets have no skill
    assert later[-1].dev_error < start.dev_error
    assert later[-1].skills > start.skills
    assert all(r.dev_regression == 0 for r in run.rounds)
    added = [p for r in later if r.report for p in r.report.patches if p.kind == "new_skill"]
    assert any(p.accepted for p in added)
    out = runs / "feedback" / "fb"
    for k in range(3):
        assert (out / f"round-{k}" / "catalog.json").exists()
        assert list((out / f"round-{k}" / "skills").glob("*.yaml"))
    assert "Error slope per round" in (out / "summary.md").read_text()
    assert run.config.dataset == "bitext"


def test_a_second_call_resumes_without_changing_the_result(
    runs: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _main() == 0
    first = _run(runs)
    capsys.readouterr()
    assert _main() == 0
    assert "round 1: already done" in capsys.readouterr().out
    assert _run(runs) == first


def test_too_few_unused_tickets_is_an_error(runs: Path) -> None:
    with pytest.raises(ValueError, match="unused build tickets"):
        _main("--regression", "1000")


def test_error_slope() -> None:
    assert feedback.error_slope([0.5]) == 0
    assert feedback.error_slope([0.3, 0.2, 0.1]) == pytest.approx(-0.1)
