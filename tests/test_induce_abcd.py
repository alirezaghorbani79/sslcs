"""The four ABCD inputs of ``sslcs.induce``, on a fake corpus with conversations and a catalog."""

import json
from pathlib import Path

import pytest

from sslcs import induce, procedures
from sslcs.adapters.datasets import abcd, bitext
from sslcs.application.routing import RouterConfig
from sslcs.application.routing_setup import RoutingSetup
from sslcs.application.teacher import Teacher
from sslcs.config import Settings
from sslcs.domain.tools import ToolCatalog
from sslcs.eval.data import LabeledTicket
from sslcs.procedures import RunProcedures, most_common_procedures
from tests.application.induction.world import VOCABULARY, WorldTeacher, labeled_items
from tests.fakes import FunctionTeacherBackend, KeywordEmbedder

GUIDE = "Pull up the account before any change."
CATALOG = ToolCatalog.model_validate(
    {
        "tools": [
            {"name": f"lookup_{s}", "description": "look up", "kind": "read"}
            for s in ("cancel_order", "track_refund", "reset_password")
        ]
    }
)
COMMON = ["--dataset", "abcd", "--n", "9", "--gap-rounds", "0", "--threshold", "0.8"]


ACTIONS = {
    "SECRET_INTENT_CANCEL": ("lookup_cancel_order",),
    "SECRET_INTENT_REFUND": ("lookup_track_refund",),
    "SECRET_INTENT_PASSWORD": ("lookup_reset_password",),
}
"""The agents' gold actions per intent: the tool of the skill the scripted teacher writes."""
EMBED = RoutingSetup(
    name="emb",
    embed_model="keyword",
    router=RouterConfig(top_k=3, max_exemplars=50),
    route_threshold=0.5,
)


def _conversations() -> list[LabeledTicket]:
    return [
        item.model_copy(
            update={
                "dialogue": f"Customer: {item.ticket.text}\nAgent: on it\n[action]: done",
                "actions": ACTIONS[item.intent],
            }
        )
        for item in labeled_items()
    ]


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FunctionTeacherBackend:
    fake = FunctionTeacherBackend(WorldTeacher())

    def fake_teacher(settings: Settings) -> Teacher:
        return Teacher(fake)

    def fake_embedder(settings: Settings) -> KeywordEmbedder:
        return KeywordEmbedder(VOCABULARY)

    def fake_load(directory: Path) -> list[LabeledTicket]:
        return _conversations()

    def fake_catalog(directory: Path) -> ToolCatalog:
        return CATALOG

    def fake_guidelines(directory: Path) -> str:
        return GUIDE

    def plain_load(directory: Path) -> list[LabeledTicket]:
        return labeled_items()

    monkeypatch.setattr(abcd, "load", fake_load)
    monkeypatch.setattr(abcd, "tool_catalog", fake_catalog)
    monkeypatch.setattr(abcd, "guidelines", fake_guidelines)
    monkeypatch.setattr(bitext, "load", plain_load)
    monkeypatch.setattr(induce, "build_teacher", fake_teacher)
    monkeypatch.setattr(induce, "build_embedder", fake_embedder)
    monkeypatch.setattr(procedures, "build_route_embedder", fake_embedder)
    monkeypatch.setattr(procedures, "EMBEDDING_SETUPS", {"emb": EMBED})
    for name in ("RUNS_DIR", "SPLITS_DIR", "DATA_DIR"):
        monkeypatch.setenv(f"SSLCS_{name}", str(tmp_path / name.lower()))
    return fake


def _run(tmp_path: Path, name: str) -> Path:
    return tmp_path / "runs_dir" / "induction" / name


def _prompts(backend: FunctionTeacherBackend, task: str) -> list[str]:
    return [r.prompt for r in backend.requests if r.task == task]


def test_tickets_with_the_catalog_and_guidelines(
    backend: FunctionTeacherBackend, tmp_path: Path
) -> None:
    assert induce.main([*COMMON, "--catalog", "--policy", "--name", "g"]) == 0
    config = json.loads((_run(tmp_path, "g") / "config.json").read_text())
    assert (config["fixed_catalog"], config["policy"], config["imagined"]) == (True, True, 0)
    assert config["induction"]["backend_guidance"] is False
    catalog = ToolCatalog.model_validate_json((_run(tmp_path, "g") / "catalog.json").read_text())
    assert catalog == CATALOG  # the corpus's own buttons, none proposed
    assert not any(r.task.startswith("tool_catalog") for r in backend.requests)
    writes = _prompts(backend, "write_skill")
    assert writes
    assert all(GUIDE in p and "## Working with the backend" not in p for p in writes)
    assert all("Agent: on it" not in r.prompt for r in backend.requests)  # tickets only
    summary = (_run(tmp_path, "g") / "summary.md").read_text()
    assert "(the corpus's own)" in summary
    assert "written guidelines shown: yes; skills written from tickets" in summary


def test_whole_conversations_feed_skill_writing_only(
    backend: FunctionTeacherBackend, tmp_path: Path
) -> None:
    assert induce.main([*COMMON, "--catalog", "--skill-input", "dialogues", "--name", "d"]) == 0
    assert "Agent: on it" not in _prompts(backend, "inventory")[0]
    writes = _prompts(backend, "write_skill")
    assert all("### Conversation 1\nCustomer:" in p and "Agent: on it" in p for p in writes)
    assert all(GUIDE not in p for p in writes)
    for request in backend.requests:
        assert "SECRET" not in request.system + request.prompt  # never a label
    coverage = json.loads((_run(tmp_path, "d") / "coverage.json").read_text())
    assert coverage["lenient"]["coverage_at"]["1"] > 0  # labelled evidence: coverage defined


def test_guidelines_only_reads_no_ticket(backend: FunctionTeacherBackend, tmp_path: Path) -> None:
    assert induce.main([*COMMON, "--catalog", "--policy", "--imagine", "6", "--name", "o"]) == 0
    run = _run(tmp_path, "o")
    report = json.loads((run / "induction.json").read_text())
    assert report["used_tickets"] == [f"imagined-{k:03d}" for k in range(1, 7)]
    assert [r["ticket_id"] for r in report["requests"]] == report["used_tickets"]
    texts = {item.ticket.text for item in labeled_items()}
    for request in backend.requests:
        assert all(text not in request.prompt for text in texts)
    assert GUIDE in _prompts(backend, "imagine_requests")[0]
    assert json.loads((run / "config.json").read_text())["imagined"] == 6
    assert (
        "requests imagined from the guidelines; no ticket was read"
        in (run / "summary.md").read_text()
    )


def test_inputs_a_corpus_cannot_provide_are_refused(backend: FunctionTeacherBackend) -> None:
    with pytest.raises(SystemExit):  # imagining needs the catalog and the guidelines
        induce.main([*COMMON, "--policy", "--imagine", "5"])
    with pytest.raises(SystemExit):
        induce.main([*COMMON, "--catalog", "--policy", "--imagine", "0"])
    plain = ["--dataset", "bitext", "--n", "6", "--gap-rounds", "0"]
    with pytest.raises(SystemExit):  # Bitext has no past conversations
        induce.main([*plain, "--skill-input", "dialogues"])
    with pytest.raises(ValueError, match="no tool catalog of its own"):
        induce.main([*plain, "--catalog"])
    with pytest.raises(ValueError, match="no written guidelines"):
        induce.main([*plain, "--policy"])


def test_procedures_are_checked_against_the_agents_actions(
    backend: FunctionTeacherBackend, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert induce.main([*COMMON, "--catalog", "--name", "abcd-t-s0"]) == 0
    imagined = ["--catalog", "--policy", "--imagine", "6", "--name", "abcd-o-s0"]
    assert induce.main([*COMMON, *imagined]) == 0
    assert induce.main(["--dataset", "bitext", "--n", "6", "--gap-rounds", "0", "--name", "b"]) == 0
    capsys.readouterr()
    assert procedures.main(["--runs", "*", "--setup", "emb"]) == 0
    out = capsys.readouterr().out
    assert "b: bitext records no agent actions; skipped" in out
    tickets_run = RunProcedures.model_validate_json(
        (_run(tmp_path, "abcd-t-s0") / "procedures-emb.json").read_text()
    )
    assert (tickets_run.split, tickets_run.tickets) == ("dev", 18)
    assert tickets_run.library.complete == 1.0  # the right skill, whose tool the agents used
    assert tickets_run.reference.complete == 1.0
    assert len(tickets_run.tasks) == 18
    only_guidelines = RunProcedures.model_validate_json(
        (_run(tmp_path, "abcd-o-s0") / "procedures-emb.json").read_text()
    )
    assert only_guidelines.reference.tasks == 18  # built from the sample the others read
    summary = (tmp_path / "runs_dir" / "aggregate" / "procedures-emb" / "summary.md").read_text()
    assert "| `abcd-t` | 1 | 1.000 ± 0.000 |" in summary
    path = _run(tmp_path, "abcd-t-s0") / "procedures-emb.json"
    stamp = path.stat().st_mtime_ns
    assert procedures.main(["--runs", "abcd-*", "--setup", "emb"]) == 0
    assert path.stat().st_mtime_ns == stamp  # kept
    assert procedures.main(["--runs", "abcd-t-*", "--setup", "emb", "--split", "test"]) == 0
    assert (_run(tmp_path, "abcd-t-s0") / "procedures-emb@test.json").exists()
    assert procedures.main(["--runs", "nothing-*", "--setup", "emb"]) == 1


def test_the_most_common_procedure_per_intent() -> None:
    items = _conversations()[:3]
    first = items[0]
    other = first.model_copy(update={"actions": ("x",)})
    assert most_common_procedures([first, other, first])[first.intent] == first.actions
    assert most_common_procedures([other, first])[first.intent] == ("x",)  # ties: first seen


def test_a_dev_limit_is_kept_and_an_empty_library_is_refused(
    backend: FunctionTeacherBackend, tmp_path: Path
) -> None:
    assert induce.main([*COMMON, "--catalog", "--dev-limit", "5", "--name", "abcd-l-s0"]) == 0
    assert procedures.main(["--runs", "abcd-l-*", "--setup", "emb"]) == 0
    limited = RunProcedures.model_validate_json(
        (_run(tmp_path, "abcd-l-s0") / "procedures-emb.json").read_text()
    )
    assert limited.tickets == 5
    for skill in (_run(tmp_path, "abcd-l-s0") / "skills").glob("*.yaml"):
        skill.unlink()
    with pytest.raises(ValueError, match="has no active skill"):
        procedures.main(["--runs", "abcd-l-*", "--setup", "emb", "--force"])


def test_reroute_skips_runs_induced_from_imagined_requests(
    backend: FunctionTeacherBackend,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from sslcs import reroute  # noqa: PLC0415

    def keyword_embedder(setup: RoutingSetup) -> KeywordEmbedder:
        return KeywordEmbedder(VOCABULARY)

    monkeypatch.setattr(reroute, "build_route_embedder", keyword_embedder)
    monkeypatch.setattr(reroute, "SETUPS", {"emb": EMBED})
    imagined = ["--catalog", "--policy", "--imagine", "6", "--name", "abcd-o-s0"]
    assert induce.main([*COMMON, *imagined]) == 0
    assert induce.main([*COMMON, "--catalog", "--name", "abcd-t-s0"]) == 0
    capsys.readouterr()
    assert reroute.main(["--setup", "emb", "--runs", "abcd-*"]) == 0
    out = capsys.readouterr().out
    assert "abcd-o-s0: induced from imagined requests" in out
    assert "setup emb: 1 of 1 runs to evaluate" in out
    assert not (_run(tmp_path, "abcd-o-s0") / "coverage-emb.json").exists()
    assert (_run(tmp_path, "abcd-t-s0") / "coverage-emb.json").exists()
