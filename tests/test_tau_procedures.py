import json
import shutil
from pathlib import Path

import pytest

from sslcs import tau_procedures
from sslcs.adapters.bench.tau import HANDOFF_TOOL, TauDomain, TauGoldTask, TauTaskTicket
from sslcs.application.routing import RouterConfig
from sslcs.application.routing_setup import RoutingSetup
from sslcs.application.teacher import Teacher
from sslcs.config import Settings
from sslcs.domain.tools import ToolCatalog
from sslcs.eval.naming import TEST_NOTE
from sslcs.induce import InductionReport
from sslcs.tau_procedures import ProcedureCheck
from tests.application.induction.world import WorldTeacher, ticket
from tests.fakes import FunctionTeacherBackend, KeywordEmbedder
from tests.helpers import EXAMPLES

CATALOG = ToolCatalog.model_validate(
    {
        "tools": [
            {"name": "find_customer_by_email", "description": "find", "kind": "read"},
            {"name": "get_order", "description": "read an order", "kind": "read"},
            {"name": "refund_api", "description": "refund", "kind": "write", "irreversible": True},
        ]
    }
)
DOMAIN = TauDomain(
    name="toy",
    catalog=CATALOG,
    policy="Authenticate first.",
    train=(TauTaskTicket(task_id="0", ticket=ticket(0, "help with my account")),),
    test_ids=("1", "2"),
)
GOLD = (
    TauGoldTask(
        task_id="1",
        ticket=ticket(1, "check my account ; refund order 5"),
        actions=("find_customer_by_email", "get_order", "refund_api"),
    ),
    TauGoldTask(
        task_id="2",
        ticket=ticket(2, "my account please"),
        actions=("find_customer_by_email", HANDOFF_TOOL),
    ),
)
KEYWORDS = RoutingSetup(
    name="v2-embed",
    embed_model="keyword",
    router=RouterConfig(top_k=3, max_exemplars=50),
    route_threshold=0.5,
)


@pytest.fixture
def library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A saved library of the two example skills; τ-bench, teacher and embedder are fakes."""
    directory = tmp_path / "lib"
    (directory / "skills").mkdir(parents=True)
    for name in ("request_refund", "authenticate_customer"):
        shutil.copy(EXAMPLES / f"{name}.yaml", directory / "skills" / f"{name}.yaml")
    (directory / "catalog.json").write_text(CATALOG.model_dump_json())
    report = InductionReport(rounds=(), used_tickets=(), teacher_usage={}, library_issues=())
    (directory / "induction.json").write_text(report.model_dump_json())

    def fake_domain(name: str) -> TauDomain:
        assert name == "toy"
        return DOMAIN

    def fake_gold(name: str, split: str) -> tuple[TauGoldTask, ...]:
        assert (name, split) == ("toy", "test")
        return GOLD

    def fake_teacher(settings: Settings) -> Teacher:
        return Teacher(FunctionTeacherBackend(WorldTeacher()))

    def fake_embedder(setup: RoutingSetup) -> KeywordEmbedder:
        return KeywordEmbedder(["account", "refund"])

    monkeypatch.setattr(tau_procedures.tau, "load_domain", fake_domain)
    monkeypatch.setattr(tau_procedures.tau, "gold_tasks", fake_gold)
    monkeypatch.setattr(tau_procedures, "build_teacher", fake_teacher)
    monkeypatch.setattr(tau_procedures, "build_route_embedder", fake_embedder)
    monkeypatch.setattr(tau_procedures, "V2_EMBED", KEYWORDS)
    monkeypatch.setenv("SSLCS_RUNS_DIR", str(tmp_path / "runs"))
    return directory


def test_requests_are_routed_and_checked_against_the_gold_actions(
    library: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["--library", str(library), "--domain", "toy", "--split", "test", "--name", "t"]
    assert tau_procedures.main(args) == 0
    out = capsys.readouterr().out
    assert TEST_NOTE in out
    result_dir = tmp_path / "runs" / "tau-procedures" / "t"
    check = ProcedureCheck.model_validate_json((result_dir / "result.json").read_text())
    assert (check.tasks, check.requests, check.split, check.setup) == (2, 3, "test", "v2-embed")
    (lib,) = check.libraries
    assert (lib.library, lib.skills) == ("lib", 2)
    first, second = lib.tasks
    assert first.routed == ("authenticate_customer", "request_refund")  # in the customer's order
    assert first.writes == ("refund_api",)
    assert first.complete
    assert first.read_recall == 1.0
    assert second.writes == (HANDOFF_TOOL,)  # a hand-over is a gold write
    assert (second.ordered, second.oracle_ordered) == (0, 1)  # only the refund skill hands over
    scores = lib.scores
    assert (scores.with_writes, scores.complete, scores.oracle_complete) == (2, 0.5, 1.0)
    summary = (result_dir / "summary.md").read_text()
    assert "| `lib` | 2 | 0.500 | 0.500 |" in summary
    assert "## `lib`: 1 incomplete tasks" in summary
    assert "- task 2: gold transfer_to_human_agents; routed authenticate_customer" in summary
    assert json.loads((result_dir / "result.json").read_text())["teacher_cost_usd"] == 0.0


def test_the_default_name_is_domain_and_split(
    library: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def train_gold(name: str, split: str) -> tuple[TauGoldTask, ...]:
        return GOLD

    monkeypatch.setattr(tau_procedures.tau, "gold_tasks", train_gold)
    assert tau_procedures.main(["--library", str(library), "--domain", "toy"]) == 0
    assert (tmp_path / "runs" / "tau-procedures" / "toy-train" / "summary.md").exists()
