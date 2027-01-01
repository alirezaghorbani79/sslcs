"""Trace-verified repair of saved runs (``sslcs.trace_repair``), on a fake corpus whose agents,
when they cancel an order, also look up the refund: a step the induced skill does not have."""

import json
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import pytest

from sslcs import induce, procedures, trace_repair
from sslcs.adapters.datasets import abcd, registry
from sslcs.application.induction import trace_repair as repair_rules
from sslcs.application.induction.models import SkillDraft
from sslcs.application.induction.steps import draft_to_skill
from sslcs.application.induction.trace_repair import RepairOutcome
from sslcs.application.routing_setup import RoutingSetup
from sslcs.application.teacher import Teacher
from sslcs.config import Settings
from sslcs.domain.skill import Skill
from sslcs.eval.data import LabeledTicket
from sslcs.procedures import RunProcedures
from tests import test_induce_abcd
from tests.application.induction.world import VOCABULARY, chain_draft, labeled_items
from tests.fakes import FunctionTeacherBackend, KeywordEmbedder
from tests.test_induce_abcd import ACTIONS, COMMON, EMBED

backend = test_induce_abcd.backend
"""The fake ABCD catalog, guidelines and scripted teacher of the induction tests."""

PRACTICE = {
    **ACTIONS,
    "SECRET_INTENT_CANCEL": ("lookup_cancel_order", "lookup_track_refund"),
}
TICKETS = ["--catalog", "--name", "abcd-t-n9-s0"]
REPAIR = ["--run", "abcd-t-n9-s0", "--setup", "emb", "--traces", "40"]


def practice_items(practice: Mapping[str, tuple[str, ...]]) -> list[LabeledTicket]:
    return [
        item.model_copy(
            update={
                "dialogue": f"Customer: {item.ticket.text}\nAgent: one moment",
                "actions": practice[item.intent],
            }
        )
        for item in labeled_items()
    ]


@pytest.fixture
def practice() -> dict[str, tuple[str, ...]]:
    return dict(PRACTICE)


@pytest.fixture
def world(
    backend: FunctionTeacherBackend,
    monkeypatch: pytest.MonkeyPatch,
    practice: dict[str, tuple[str, ...]],
) -> None:
    def load(directory: Path) -> list[LabeledTicket]:
        return practice_items(practice)

    def teacher(settings: Settings) -> Teacher:
        return Teacher(backend)

    def embedder(setup: RoutingSetup) -> KeywordEmbedder:
        return KeywordEmbedder(VOCABULARY)

    monkeypatch.setattr(abcd, "load", load)
    monkeypatch.setattr(trace_repair, "build_teacher", teacher)
    monkeypatch.setattr(trace_repair, "build_route_embedder", embedder)
    monkeypatch.setattr(trace_repair, "EMBEDDING_SETUPS", {"emb": EMBED})
    assert induce.main([*COMMON, *TICKETS]) == 0


def _run(tmp_path: Path, name: str) -> Path:
    return tmp_path / "runs_dir" / "induction" / name


def _report(tmp_path: Path, name: str) -> trace_repair.RepairReport:
    path = _run(tmp_path, name) / "repair.json"
    return trace_repair.RepairReport.model_validate_json(path.read_text())


def _complete(tmp_path: Path, name: str) -> float:
    path = _run(tmp_path, name) / "procedures-emb.json"
    return RunProcedures.model_validate_json(path.read_text()).library.complete


@pytest.mark.usefixtures("world")
def test_a_verified_repair_learns_the_agents_step_and_the_check_sees_it(
    tmp_path: Path, backend: FunctionTeacherBackend, capsys: pytest.CaptureFixture[str]
) -> None:
    assert trace_repair.main(REPAIR) == 0
    report = _report(tmp_path, "abcd-t-repair-n9-s0")
    assert (report.mode, report.traces, report.route_fix) == ("verified", 40, True)
    assert sum(report.kinds.values()) == 40
    assert report.kinds["procedure"] > 0
    ((group,),) = report.groups.values()
    assert (group.skill_id, group.missing, group.after) == (
        "cancel_order",
        "lookup_track_refund",
        "lookup_cancel_order",
    )
    (outcome,) = report.outcomes
    assert outcome.accepted
    assert len(outcome.gained) == len(group.traces)
    assert len(outcome.shown) == 3
    repaired = _run(tmp_path, "abcd-t-repair-n9-s0")
    assert "lookup_track_refund" in (repaired / "skills" / "cancel_order.yaml").read_text()
    config = json.loads((repaired / "config.json").read_text())
    assert (config["repaired"], config["repair_traces"], config["base_run"]) == (
        "verified",
        40,
        "abcd-t-n9-s0",
    )
    induction = json.loads((repaired / "induction.json").read_text())
    assert set(outcome.gained) <= set(induction["used_tickets"])  # their texts can be routed
    assert any(k.startswith("repair/trace_repair") for k in induction["teacher_usage"])
    prompts = [r.prompt for r in backend.requests if r.task == "trace_repair"]
    assert "Agent's actions, in order: lookup_cancel_order -> lookup_track_refund" in prompts[0]
    for request in backend.requests:
        assert "SECRET" not in request.system + request.prompt  # never a label
    assert "repairs accepted: 1 of 1" in capsys.readouterr().out
    assert procedures.main(["--runs", "abcd-t-*", "--setup", "emb"]) == 0
    assert _complete(tmp_path, "abcd-t-n9-s0") < 1.0  # the cancellations fail before
    assert _complete(tmp_path, "abcd-t-repair-n9-s0") == 1.0
    assert trace_repair.main(REPAIR) == 0
    assert "done already" in capsys.readouterr().out
    assert trace_repair.main([*REPAIR, "--force", "--no-route-fix"]) == 0
    assert not _report(tmp_path, "abcd-t-prepair-n9-s0").route_fix


@pytest.mark.usefixtures("world")
def test_the_unverified_baseline_matches_the_verified_budget(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="needs a verified run"):
        trace_repair.main([*REPAIR, "--mode", "unverified"])
    assert trace_repair.main(REPAIR) == 0
    assert trace_repair.main([*REPAIR, "--mode", "unverified"]) == 0
    verified = _report(tmp_path, "abcd-t-repair-n9-s0")
    blind = _report(tmp_path, "abcd-t-urepair-n9-s0")
    assert (blind.mode, blind.kinds, blind.moved, blind.route_fix) == ("unverified", {}, 0, False)
    assert [(o.skill_id, len(o.shown)) for o in blind.outcomes] == [
        (o.skill_id, len(o.shown)) for o in verified.outcomes
    ]
    summary = (_run(tmp_path, "abcd-t-urepair-n9-s0") / "summary.md").read_text()
    assert "skills revised without the check: 1" in summary


@pytest.mark.usefixtures("world")
def test_runs_that_cannot_be_repaired_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="pass --name"):
        trace_repair.default_name("odd", "verified", True)
    with pytest.raises(ValueError, match="not an induction run"):
        trace_repair.main(["--run", "abcd-x-n9-s0", "--setup", "emb"])
    plain = ["--dataset", "bitext", "--n", "6", "--gap-rounds", "0", "--name", "b-n6-s0"]
    assert induce.main(plain) == 0
    with pytest.raises(ValueError, match="records no agent actions"):
        trace_repair.main(["--run", "b-n6-s0", "--setup", "emb"])


@pytest.mark.parametrize(
    "practice",
    [{**PRACTICE, "SECRET_INTENT_PASSWORD": ("lookup_track_refund",)}],
)
@pytest.mark.usefixtures("world")
def test_a_message_whose_trace_another_skill_reproduces_moves_there(tmp_path: Path) -> None:
    assert trace_repair.main(REPAIR) == 0
    report = _report(tmp_path, "abcd-t-repair-n9-s0")
    assert report.kinds["routing"] == report.moved > 0
    skills = _run(tmp_path, "abcd-t-repair-n9-s0") / "skills"
    refund = (skills / "track_refund.yaml").read_text()
    password = (skills / "reset_password.yaml").read_text()
    moved = [line for line in refund.splitlines() if "password-" in line]
    assert len(moved) == report.moved  # the password messages now route to the refund skill
    assert all(line.strip() not in password for line in moved)


@pytest.mark.usefixtures("world")
def test_an_extra_repair_lets_agents_skip_a_step_the_skill_forced(
    tmp_path: Path,
    practice: dict[str, tuple[str, ...]],
    backend: FunctionTeacherBackend,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert trace_repair.main(REPAIR) == 0  # cancel_order now always looks up the refund
    practice["SECRET_INTENT_CANCEL"] = ("lookup_cancel_order",)  # which these agents never do
    extra = ["--run", "abcd-t-repair-n9-s0", "--setup", "emb", "--traces", "40", "--mode", "extra"]
    assert trace_repair.main(extra) == 0
    report = _report(tmp_path, "abcd-t-repair-xrepair-n9-s0")
    assert (report.mode, report.moved, report.route_fix) == ("extra", 0, False)
    ((group,),) = report.groups.values()
    assert (group.kind, group.missing, group.after) == (
        "extra",
        "lookup_track_refund",
        "lookup_cancel_order",
    )
    (outcome,) = report.outcomes
    assert outcome.accepted
    assert report.kinds["exact after"] == report.kinds["exact before"] + len(group.traces)
    assert any(r.task == "extra_repair" for r in backend.requests)
    assert "forced extra steps: 1 supported groups in 1 skills" in capsys.readouterr().out
    assert procedures.main(["--runs", "abcd-t-repair*", "--setup", "emb"]) == 0
    assert _complete(tmp_path, "abcd-t-repair-xrepair-n9-s0") == 1.0


@pytest.mark.usefixtures("world")
def test_mined_paths_are_integrated_and_withheld_logs_shrink_the_traces(
    tmp_path: Path,
    practice: dict[str, tuple[str, ...]],
    backend: FunctionTeacherBackend,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def withheld_types(directory: Path, fraction: float, seed: int) -> frozenset[str]:
        return frozenset({"SECRET_INTENT_REFUND", "SECRET_INTENT_PASSWORD"})

    monkeypatch.setattr(abcd, "held_out", withheld_types)
    assert trace_repair.main(REPAIR) == 0  # cancel_order now always looks up the refund
    practice["SECRET_INTENT_CANCEL"] = ("lookup_cancel_order",)  # which these agents never do
    paths = ["--run", "abcd-t-repair-n9-s0", "--setup", "emb", "--traces", "40", "--mode", "paths"]
    assert trace_repair.main(paths) == 0
    report = _report(tmp_path, "abcd-t-repair-mrepair-n9-s0")
    assert (report.mode, report.min_share, report.unlogged) == ("paths", 0.05, 0.0)
    ((group,),) = report.groups.values()
    assert (group.kind, group.missing) == ("path", "lookup_cancel_order")
    (outcome,) = report.outcomes
    assert outcome.accepted
    assert any(r.task == "path_repair" for r in backend.requests)
    assert "mined paths to integrate: 1 supported groups in 1 skills" in capsys.readouterr().out
    assert procedures.main(["--runs", "abcd-t-repair-mrepair*", "--setup", "emb"]) == 0
    assert _complete(tmp_path, "abcd-t-repair-mrepair-n9-s0") == 1.0
    assert trace_repair.main([*REPAIR, "--unlogged", "0.5"]) == 0
    withheld = _report(tmp_path, "abcd-t-u50-repair-n9-s0")
    assert withheld.unlogged == 0.5
    assert withheld.traces < 40  # the conversations of two of the three request types are gone


def test_drifted_agents_skip_the_checks_before_a_consequential_action() -> None:
    actions = ("pull-up-account", "verify-identity", "validate-purchase", "offer-refund")
    assert trace_repair.skip_checks(actions) == ("pull-up-account", "offer-refund")
    after = ("verify-identity", "offer-refund", "validate-purchase")
    assert trace_repair.skip_checks(after) == ("offer-refund", "validate-purchase")
    assert trace_repair.skip_checks(("verify-identity",)) == ("verify-identity",)


@pytest.mark.usefixtures("world")
def test_drift_changes_the_drifted_types_traces_and_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def drifting_types(directory: Path, fraction: float, seed: int) -> frozenset[str]:
        return frozenset({"SECRET_INTENT_CANCEL"})

    monkeypatch.setattr(abcd, "held_out", drifting_types)
    monkeypatch.setattr(trace_repair, "DRIFT_CHECKS", frozenset({"lookup_cancel_order"}))
    monkeypatch.setattr(trace_repair, "DRIFT_CONSEQUENTIAL", frozenset({"lookup_track_refund"}))
    assert trace_repair.main([*REPAIR, "--drift", "0.5", "--per-group", "1"]) == 0
    report = _report(tmp_path, "abcd-t-d50-repair-n9-s0")
    assert (report.drift, report.per_group) == (0.5, 1)
    assert report.drifted > 0
    assert "practice drift: in 50% of the request types" in capsys.readouterr().out
    assert trace_repair.default_name("abcd-t-n9-s0", "extra", True, 0.5, 0.5) == (
        "abcd-t-u50-d50-xrepair-n9-s0"
    )


@pytest.mark.usefixtures("world")
def test_the_guard_is_recorded_in_the_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert trace_repair.main([*REPAIR, "--guard-checks", "--name", "abcd-t-g-repair-n9-s0"]) == 0
    report = _report(tmp_path, "abcd-t-g-repair-n9-s0")
    assert (report.guard, report.guarded) == (True, {})
    assert "check guard: 0 accepted revisions rejected" in capsys.readouterr().out


def test_the_guard_keeps_the_old_skill_when_a_revision_opens_an_unguarded_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old = draft_to_skill(SkillDraft.model_validate(chain_draft("a", ["x"], [])), "s", ())
    new = draft_to_skill(SkillDraft.model_validate(chain_draft("a", ["y"], [])), "s", ())

    def opens(old: Skill, new: Skill) -> tuple[str, ...]:
        return ("y without x",)

    monkeypatch.setattr(trace_repair, "opened_skips", opens)
    repairer = trace_repair.Repairer.__new__(trace_repair.Repairer)
    repairer.guard, repairer.guarded, repairer.skills = True, {}, {"s": old}
    outcome = RepairOutcome(skill_id="s", accepted=True, attempts=1, shown=())
    repairer._keep([(new, outcome)])  # pyright: ignore[reportPrivateUsage]
    assert repairer.skills["s"] is old
    assert repairer.guarded == {"s": ("y without x",)}


@pytest.mark.usefixtures("world")
def test_the_ablations_of_the_check_and_the_gate(
    tmp_path: Path, backend: FunctionTeacherBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    def nothing(skill: Skill, traces: object) -> frozenset[str]:
        return frozenset()

    with pytest.raises(ValueError, match="verified mode only"):
        trace_repair.main([*REPAIR, "--mode", "extra", "--accept-all"])
    assert trace_repair.main([*REPAIR, "--no-gate"]) == 0
    assert not _report(tmp_path, "abcd-t-ngrepair-n9-s0").gate
    ungated = [r.prompt for r in backend.requests if r.task == "trace_repair"]
    assert "leave 'refused' empty" in ungated[-1]
    monkeypatch.setattr(repair_rules, "reproduced", nothing)  # the check now rejects everything
    assert trace_repair.main(REPAIR) == 0
    assert trace_repair.main([*REPAIR, "--accept-all"]) == 0
    checked = _report(tmp_path, "abcd-t-repair-n9-s0").outcomes
    unchecked = _report(tmp_path, "abcd-t-arepair-n9-s0")
    assert not unchecked.check
    assert [(o.accepted, o.attempts) for o in checked] == [(False, 2)]
    assert [(o.accepted, o.attempts) for o in unchecked.outcomes] == [(True, 1)]
    assert [o.shown for o in checked] == [o.shown for o in unchecked.outcomes]


def test_logged_request_types_are_nested(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    items = labeled_items()
    types = sorted({i.intent for i in items})
    half = frozenset(types[: len(types) // 2])

    def load(name: str, settings: Settings) -> object:
        return SimpleNamespace(items=items)

    def held_out(name: str, settings: Settings, holdout: float, seed: int) -> frozenset[str]:
        return half

    monkeypatch.setattr(registry, "load", load)
    monkeypatch.setattr(registry, "held_out_intents", held_out)
    settings = Settings()
    assert registry.unlogged_intents("abcd", settings, 0.5, 0) == half
    few, many = (registry.unlogged_intents("abcd", settings, u, 0) for u in (0.25, 0.75))
    assert few <= half <= many
    with pytest.raises(ValueError, match="between 0 and 1"):
        registry.unlogged_intents("abcd", settings, 1.0, 0)
