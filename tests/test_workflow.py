"""Workflow discovery on saved runs (``sslcs.workflow``), on the fake ABCD of the repair tests:
agents cancelling an order also look up the refund, which the induced skill does not do."""

import re
from pathlib import Path

import pytest

from sslcs import workflow
from sslcs.application.routing_setup import RoutingSetup
from sslcs.application.teacher import Teacher
from sslcs.config import Settings
from sslcs.ports.llm import JsonSchema, JsonValue, TeacherCallError, TeacherRequest
from tests import test_induce_abcd, test_trace_repair
from tests.application.induction.world import VOCABULARY
from tests.fakes import FunctionTeacherBackend, KeywordEmbedder
from tests.helpers import example_skill

backend = test_induce_abcd.backend
practice = test_trace_repair.practice
world = test_trace_repair.world
"""The fake ABCD run of the repair tests (``abcd-t-n9-s0``)."""

TOOL_OF = {
    "cancel": "lookup_cancel_order",
    "refund": "lookup_track_refund",
    "password": "lookup_reset_password",
}


def _keyword(prompt: str) -> str:
    conversation = prompt.rsplit("Conversation:\n", 1)[1]
    return next(k for k in TOOL_OF if k in conversation)


def reader(request: TeacherRequest, schema: JsonSchema) -> JsonValue:
    """Chooses the path of the conversation's own tool, or lists that tool alone."""
    assert "[action]" not in request.prompt
    tool = TOOL_OF[_keyword(request.prompt)]
    if request.task == "workflow_skills":
        if "password" in request.prompt.rsplit("Conversation:\n", 1)[1]:
            return {"path": "P9.9"}  # a path that does not exist predicts nothing
        found = re.search(rf"(P\d+\.\d+): {tool}\n", request.system + "\n")
        assert found is not None
        return {"path": found.group(1)}
    if request.task == "workflow_examples":
        assert "Buttons clicked: " in request.prompt
    if "refund" in request.prompt.rsplit("Conversation:\n", 1)[1]:
        return {"wrong": True}  # an invalid answer predicts nothing
    return {"actions": [tool]}


@pytest.fixture
def reading(monkeypatch: pytest.MonkeyPatch) -> FunctionTeacherBackend:
    fake = FunctionTeacherBackend(reader)

    def teacher(settings: Settings) -> Teacher:
        assert settings.teacher_model == "reader-model"
        return Teacher(fake)

    def embedder(setup: RoutingSetup) -> KeywordEmbedder:
        return KeywordEmbedder(VOCABULARY)

    monkeypatch.setattr(workflow, "build_teacher", teacher)
    monkeypatch.setattr(workflow, "build_route_embedder", embedder)
    return fake


RUN = ["--run", "abcd-t-n9-s0", "--reader", "reader-model"]


def _result(tmp_path: Path, name: str) -> workflow.WorkflowResult:
    path = tmp_path / "runs_dir" / "workflow" / name / "result.json"
    return workflow.WorkflowResult.model_validate_json(path.read_text())


@pytest.mark.usefixtures("world")
def test_choosing_a_path_scores_exact_match_and_its_ceiling(
    tmp_path: Path, reading: FunctionTeacherBackend, capsys: pytest.CaptureFixture[str]
) -> None:
    assert workflow.main(RUN) == 0
    result = _result(tmp_path, "abcd-t-n9-s0-skills")
    cancel = [t for t in result.tasks if t.task_id.startswith("cancel")]
    refund = [t for t in result.tasks if t.task_id.startswith("refund")]
    password = [t for t in result.tasks if t.task_id.startswith("password")]
    assert cancel
    assert refund
    assert password
    assert not any(t.exact or t.listed for t in cancel)  # the skill lacks the refund look-up
    assert all(t.exact and t.listed for t in refund)
    assert all(t.listed and t.predicted == () for t in password)  # an unknown path id
    assert result.exact == pytest.approx(len(refund) / result.tickets)
    assert result.ceiling == pytest.approx((len(refund) + len(password)) / result.tickets)
    assert result.paths == 3
    out = capsys.readouterr().out
    assert "ceiling (gold among the 3 paths shown)" in out
    assert workflow.main(RUN) == 0  # done already: the summary again, no new request
    assert "action-only exact match" in capsys.readouterr().out
    assert len(reading.requests) == result.tickets


@pytest.mark.usefixtures("world")
def test_a_reader_shown_the_conditions_writes_its_own_folder(
    tmp_path: Path, reading: FunctionTeacherBackend
) -> None:
    assert workflow.main([*RUN, "--conditions", "--limit", "5"]) == 0
    assert (
        tmp_path / "runs_dir" / "workflow" / "abcd-t-n9-s0-skills-cond-5" / "result.json"
    ).exists()
    assert "conditions in brackets" in reading.requests[0].system


def test_procedures_text_shows_each_paths_conditions() -> None:
    skills = [example_skill("request_refund")]
    table = workflow.path_table(skills)
    text = workflow.procedures_text(skills, table, conditions=workflow.condition_table(skills))
    assert "[if (exists($order_id)" in text  # several alternatives, joined with "or"
    assert ") or (" in text
    assert "[if" not in workflow.procedures_text(skills, table)
    assert workflow.procedures_text(
        skills, table, conditions={pid: ((), ("x",)) for pid in table}
    ) == workflow.procedures_text(skills, table)  # a path some walk reaches unconditionally


@pytest.mark.usefixtures("world")
def test_a_local_reader_writes_its_own_folder(
    tmp_path: Path, reading: FunctionTeacherBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    def teacher(settings: Settings) -> Teacher:
        assert settings.teacher_model == "local:qwen3:8b"
        return Teacher(reading)

    monkeypatch.setattr(workflow, "build_teacher", teacher)
    assert workflow.main(["--run", "abcd-t-n9-s0", "--reader", "local:qwen3:8b"]) == 0
    runs = tmp_path / "runs_dir" / "workflow"
    assert (runs / "abcd-t-n9-s0-skills-qwen3-8b" / "result.json").exists()
    assert not (runs / "abcd-t-n9-s0-skills").exists()  # the Claude reader's folder is untouched


@pytest.mark.usefixtures("world")
@pytest.mark.parametrize("mode", ["guidelines", "hybrid", "examples", "counts"])
def test_listing_the_actions_with_guidelines_skills_or_examples(
    tmp_path: Path, reading: FunctionTeacherBackend, mode: str
) -> None:
    assert workflow.main([*RUN, "--mode", mode, "--split", "test", "--limit", "5"]) == 0
    result = _result(tmp_path, f"abcd-t-n9-s0-{mode}-5@test")
    assert (result.mode, result.split, result.tickets) == (mode, "test", 5)
    assert result.ceiling == 0.0 or mode != "guidelines"
    for task in result.tasks:
        if task.task_id.startswith("refund"):
            assert task.predicted == ()  # the invalid answer
        elif task.task_id.startswith("password"):
            assert task.exact
    system = reading.requests[0].system
    assert "Guidelines:" in system
    assert ("P1.1:" in system) == (mode != "guidelines")


@pytest.mark.usefixtures("world")
def test_runs_that_cannot_be_read_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not an induction run"):
        workflow.main(["--run", "abcd-x-n9-s0"])


def test_the_examples_are_the_most_similar_recorded_conversations() -> None:
    items = test_trace_repair.practice_items(test_trace_repair.PRACTICE)
    pool = workflow.Examples([*items[:20], *items[60:80]], KeywordEmbedder(VOCABULARY), k=2)
    (shown,) = pool.nearest([items[-1]])  # a password request, not in the pool
    assert shown.count("Buttons clicked: lookup_reset_password") == 2
    assert workflow.without_actions("A: hi\n[action]: x\nB: ok") == "A: hi\nB: ok"


@pytest.mark.usefixtures("world")
def test_a_dropped_call_is_retried_and_a_lasting_failure_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    failures = {"left": 1}

    def flaky(request: TeacherRequest, schema: JsonSchema) -> JsonValue:
        if failures["left"]:
            failures["left"] -= 1
            raise TeacherCallError("API Error: Connection dropped")
        return reader(request, schema)

    backend = FunctionTeacherBackend(flaky)

    def teacher(settings: Settings) -> Teacher:
        return Teacher(backend)

    monkeypatch.setattr(workflow, "build_teacher", teacher)
    monkeypatch.setattr(workflow, "RETRY_WAIT", 0.0)
    assert workflow.main([*RUN, "--mode", "guidelines", "--limit", "3", "--workers", "1"]) == 0
    assert len(backend.requests) == 4  # one call failed once and was retried
    failures["left"] = workflow.RETRIES
    with pytest.raises(TeacherCallError):
        workflow.main([*RUN, "--mode", "hybrid", "--limit", "1", "--workers", "1"])
