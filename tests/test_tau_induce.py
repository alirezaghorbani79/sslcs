import json
from pathlib import Path

import pytest

from sslcs import tau_induce
from sslcs.adapters.bench.tau import TauDomain, TauTaskTicket
from sslcs.application.teacher import Teacher
from sslcs.config import Settings
from sslcs.domain.tools import ToolCatalog
from tests.application.induction.world import VOCABULARY, WorldTeacher, ticket
from tests.fakes import FunctionTeacherBackend, KeywordEmbedder

POLICY = "Authenticate the customer before any change."
CATALOG = ToolCatalog.model_validate(
    {
        "tools": [
            {"name": f"lookup_{s}", "description": "look up", "kind": "read"}
            for s in ("cancel_order", "track_refund", "reset_password")
        ]
    }
)
TEXTS = [
    "please cancel my order ; reset my password",
    "cancel purchase now",
    "where is my refund",
    "hello?",
]
DOMAIN = TauDomain(
    name="toy",
    catalog=CATALOG,
    policy=POLICY,
    train=tuple(
        TauTaskTicket(task_id=str(i), ticket=ticket(i, text)) for i, text in enumerate(TEXTS)
    ),
    test_ids=("90", "91"),
)


@pytest.fixture
def world() -> WorldTeacher:
    return WorldTeacher()


@pytest.fixture
def backend(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, world: WorldTeacher
) -> FunctionTeacherBackend:
    fake = FunctionTeacherBackend(world)

    def fake_teacher(settings: Settings) -> Teacher:
        return Teacher(fake)

    def fake_embedder(settings: Settings) -> KeywordEmbedder:
        return KeywordEmbedder(VOCABULARY)

    def fake_domain(name: str) -> TauDomain:
        assert name == "toy"
        return DOMAIN

    monkeypatch.setattr(tau_induce.tau, "load_domain", fake_domain)
    monkeypatch.setattr(tau_induce, "build_teacher", fake_teacher)
    monkeypatch.setattr(tau_induce, "build_embedder", fake_embedder)
    monkeypatch.setenv("SSLCS_RUNS_DIR", str(tmp_path / "runs"))
    return fake


def test_policy_variant(
    backend: FunctionTeacherBackend, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert tau_induce.main(["--domain", "toy", "--variant", "policy", "--workers", "1"]) == 0
    run = tmp_path / "runs" / "tau" / "toy-policy"
    for name in ("config.json", "catalog.json", "induction.json", "summary.md"):
        assert (run / name).exists(), name
    skills = sorted(p.stem for p in (run / "skills").glob("*.yaml"))
    assert skills == ["cancel_order", "reset_password", "track_refund"]
    config = json.loads((run / "config.json").read_text())
    assert (config["variant"], config["train_tasks"]) == ("policy", 4)
    induction = config["induction"]
    assert induction["gap_rounds"] == 0
    assert induction["split_requests"]
    assert induction["audit_groups"]
    assert induction["place_leftovers"]
    report = json.loads((run / "induction.json").read_text())
    assert [r["ticket_id"] for r in report["requests"]] == ["w000#r1", "w000#r2"]
    assert ToolCatalog.model_validate_json((run / "catalog.json").read_text()) == CATALOG
    tasks = [r.task for r in backend.requests]
    assert not any(t.startswith("tool_catalog") for t in tasks)  # the catalog is fixed
    writes = [r.prompt for r in backend.requests if r.task == "write_skill"]
    assert writes
    assert all(POLICY in prompt for prompt in writes)
    used = json.loads((run / "induction.json").read_text())["used_tickets"]
    assert sorted(used) == [f"w{i:03d}" for i in range(4)]  # train tickets only
    out = capsys.readouterr().out
    assert "variant **policy** (train tickets + policy document)" in out
    assert "test tasks read: 0" in out
    assert "| `cancel_order` |" in out


def test_tickets_variant_never_shows_the_policy(
    backend: FunctionTeacherBackend, tmp_path: Path
) -> None:
    assert tau_induce.main(["--domain", "toy", "--variant", "tickets", "--name", "abl"]) == 0
    assert (tmp_path / "runs" / "tau" / "abl" / "summary.md").exists()
    assert all(POLICY not in r.prompt for r in backend.requests)


def test_summary_lists_failed_groups(
    backend: FunctionTeacherBackend, world: WorldTeacher, tmp_path: Path
) -> None:
    world.always_invalid = {"track_refund"}
    tau_induce.main(["--domain", "toy", "--workers", "1"])
    text = (tmp_path / "runs" / "tau" / "toy-policy" / "summary.md").read_text()
    assert "## Failed groups" in text
    assert "`track_refund` (1 tickets)" in text


def test_split_only_makes_no_other_teacher_calls(
    backend: FunctionTeacherBackend, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert tau_induce.main(["--domain", "toy", "--split-only"]) == 0
    assert {r.task for r in backend.requests} == {"split_requests"}
    report = (tmp_path / "runs" / "tau" / "toy-split" / "requests.md").read_text()
    assert report.startswith("# Request split: 4 tickets -> 5 requests (1 compound tickets)")
    assert "## `w000` (compound)" in report
    assert "1. please cancel my order\n2. reset my password" in report
    assert "## `w001`\n\n> cancel purchase now\n" in report
    assert not (tmp_path / "runs" / "tau" / "toy-policy").exists()
    assert "4 tickets -> 5 requests" in capsys.readouterr().out


def test_policy_only_variant_reads_no_ticket(
    backend: FunctionTeacherBackend, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--domain", "toy", "--variant", "policy-only", "--imagine", "6", "--workers", "1"]
    assert tau_induce.main(args) == 0
    run = tmp_path / "runs" / "tau" / "toy-policy-only"
    config = json.loads((run / "config.json").read_text())
    assert (config["train_tasks"], config["imagined_requests"]) == (0, 6)
    assert config["induction"]["split_requests"] is False  # imagined requests are single
    report = json.loads((run / "induction.json").read_text())
    assert report["used_tickets"] == [f"imagined-{k:03d}" for k in range(1, 7)]
    assert [r["ticket_id"] for r in report["requests"]] == report["used_tickets"]  # texts kept
    skills = sorted(p.stem for p in (run / "skills").glob("*.yaml"))
    assert skills == ["cancel_order", "reset_password", "track_refund"]
    for request in backend.requests:
        assert all(text not in request.prompt for text in TEXTS)  # no train ticket was read
    writes = [r.prompt for r in backend.requests if r.task == "write_skill"]
    assert writes
    assert all(POLICY in prompt for prompt in writes)
    assert "1. I want to cancel my order (case 0)" in (run / "imagined.md").read_text()
    out = capsys.readouterr().out
    assert "6 requests imagined from the policy document, no ticket read" in out
    assert "train tasks read: 0" in out


def test_policy_only_needs_the_number_of_requests(backend: FunctionTeacherBackend) -> None:
    with pytest.raises(SystemExit):
        tau_induce.main(["--domain", "toy", "--variant", "policy-only"])
    with pytest.raises(SystemExit):
        tau_induce.main(["--domain", "toy", "--variant", "policy-only", "--imagine", "0"])
