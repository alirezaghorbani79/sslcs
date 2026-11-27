"""Lean skills: rewriting a library for a small model's context (teacher scripted)."""

import json
import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import JsonValue

from sslcs import tau_lean
from sslcs.adapters.skill_yaml import read_skill
from sslcs.application.induction.lean import (
    MAX_CHARS,
    MAX_PITFALLS,
    MAX_STEP_WORDS,
    lean_check,
    lean_prompt,
    lean_skill,
    lean_system,
)
from sslcs.application.induction.models import SkillDraft
from sslcs.application.repair import RepairFailedError
from sslcs.application.teacher import Teacher
from sslcs.config import Settings
from sslcs.domain.skill import Origin, Skill
from sslcs.domain.tools import ToolCatalog
from sslcs.ports.llm import JsonSchema, TeacherRequest
from tests.fakes import FunctionTeacherBackend
from tests.helpers import example_skill
from tests.test_tau_induce import DOMAIN
from tests.test_tau_run import library  # noqa: F401  # pyright: ignore[reportUnusedImport]

PITFALLS = ["Refund only to the order's original payment method."]


def _draft(skill: Skill, pitfalls: list[str] = PITFALLS) -> dict[str, JsonValue]:
    data = skill.model_dump(mode="json")
    data["policy"]["pitfalls"] = pitfalls
    return {k: data[k] for k in ("name", "scheduling", "structure", "policy")}


CATALOG = ToolCatalog.model_validate(
    {
        "tools": [
            {
                "name": "get_order",
                "description": "Fetch an order",
                "kind": "read",
                "parameters": [{"name": "order_id", "type": "identifier", "description": "Order"}],
            },
            {
                "name": "refund_api",
                "description": "Refund an order",
                "kind": "write",
                "irreversible": True,
                "parameters": [{"name": "order_id", "type": "identifier", "description": "Order"}],
            },
        ]
    }
)
REFUND = example_skill("request_refund")


def test_the_lean_prompt_has_the_skill_its_tickets_and_the_tools() -> None:
    system = lean_system(6)
    assert "At most 6 steps in total" in system
    assert "MAX_STEPS" not in system
    assert "pitfalls" in system
    prompt = lean_prompt(REFUND, ["refund order 7 please"], CATALOG)
    assert "Rewrite the skill 'request_refund' as a lean skill." in prompt
    assert "# Request refund" in prompt  # the skill, as the review document
    assert "- refund order 7 please" in prompt
    assert "refund_api" in prompt


def test_the_lean_check_adds_the_step_limit_and_pitfalls_to_the_validator() -> None:
    check = lean_check(REFUND, CATALOG, frozenset({"authenticate_customer"}), max_steps=8)
    draft = SkillDraft.model_validate(_draft(REFUND))
    assert check(draft) == []
    tight = lean_check(REFUND, CATALOG, frozenset({"authenticate_customer"}), max_steps=5)
    assert tight(draft) == ["the skill has 8 steps; a lean skill has at most 5"]
    none = draft.model_copy(update={"policy": draft.policy.model_copy(update={"pitfalls": ()})})
    assert check(none) == [f"give 1-{MAX_PITFALLS} pitfalls (got 0)"]


def test_a_lean_skill_keeps_identity_and_evidence_and_is_one_version_later() -> None:
    answers: list[JsonValue] = [_draft(REFUND, pitfalls=[]), _draft(REFUND)]  # first one repaired

    def handler(request: TeacherRequest, schema: JsonSchema) -> JsonValue:
        assert request.task.startswith("lean_skill")
        return answers.pop(0)

    backend = FunctionTeacherBackend(handler)
    lean = lean_skill(
        Teacher(backend),
        REFUND,
        ["refund order 7"],
        CATALOG,
        known_skills=frozenset({"request_refund", "authenticate_customer"}),
    )
    assert (lean.skill_id, lean.version) == ("request_refund", REFUND.version + 1)
    assert lean.policy.pitfalls == tuple(PITFALLS)
    assert lean.provenance.origin is Origin.REFINED
    assert lean.provenance.evidence == REFUND.provenance.evidence
    assert "lean rewrite of v1" in lean.provenance.note
    assert len(backend.requests) == 2  # one repair round


def test_a_rewrite_that_stays_invalid_is_an_error() -> None:
    backend = FunctionTeacherBackend(lambda request, schema: _draft(REFUND, pitfalls=[]))
    with pytest.raises(RepairFailedError):
        lean_skill(Teacher(backend), REFUND, [], CATALOG, max_repairs=1)


def test_the_command_rewrites_a_library_resumably(
    library: Path,  # noqa: F811 - the fixture
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    skills = [read_skill(p) for p in (library / "skills").glob("*.yaml")]
    originals = {str(s.skill_id): s for s in skills}
    failing = sorted(originals)[0]

    def handler(request: TeacherRequest, schema: JsonSchema) -> JsonValue:
        found = re.search(r"Rewrite the skill '(\w+)'", request.prompt)
        assert found is not None
        skill = originals[found.group(1)]
        return _draft(skill, pitfalls=[] if skill.skill_id == failing else PITFALLS)

    backend = FunctionTeacherBackend(handler)

    def fake_teacher(settings: Settings) -> Teacher:
        return Teacher(backend)

    def fake_domain(name: str) -> Any:
        return DOMAIN

    monkeypatch.setattr(tau_lean, "build_teacher", fake_teacher)
    monkeypatch.setattr(tau_lean.tau, "load_domain", fake_domain)
    out = tmp_path / "lean"
    assert tau_lean.main(["--library", str(library), "--out", str(out), "--with-policy"]) == 0
    assert all(DOMAIN.policy in r.prompt for r in backend.requests)
    lean = {p.stem: read_skill(p) for p in (out / "skills").glob("*.yaml")}
    assert set(lean) == set(originals)
    assert lean[failing] == originals[failing]  # the invalid rewrite: kept as it was
    rewritten = [s for s in lean.values() if s.skill_id != failing]
    assert all(s.policy.pitfalls == tuple(PITFALLS) for s in rewritten)
    assert (out / "skills" / f"{rewritten[0].skill_id}.md").exists()
    for name in ("catalog.json", "induction.json"):
        assert (out / name).read_text() == (library / name).read_text()
    config = json.loads((out / "config.json").read_text())
    assert config["kept_original"] == [failing]
    assert config["with_policy"] is True
    text = (out / "summary.md").read_text()
    assert f"kept in their original form (rewrite stayed invalid): {failing}" in text
    calls = len(backend.requests)
    capsys.readouterr()
    assert tau_lean.main(["--library", str(library), "--out", str(out), "--with-policy"]) == 0
    assert len(backend.requests) == calls  # done skills are not rewritten again


def test_wordy_steps_and_long_skills_are_sent_back() -> None:
    check = lean_check(REFUND, CATALOG, frozenset({"authenticate_customer"}), max_steps=8)
    data = _draft(REFUND)
    steps: Any = data["structure"]["scenes"][0]["steps"]  # type: ignore[index]
    steps[0]["instruction"] = "word " * (MAX_STEP_WORDS + 1)
    problems = check(SkillDraft.model_validate(data))
    assert problems == [
        f"instructions over {MAX_STEP_WORDS} words in steps extract_order: shorten them"
    ]
    data = _draft(REFUND)
    data["scheduling"]["goal"] = "x" * MAX_CHARS  # type: ignore[index]
    (problem,) = check(SkillDraft.model_validate(data))
    assert problem.startswith("the skill reads as ")
    assert f"at most {MAX_CHARS}" in problem


def test_the_policy_goes_into_the_prompt_when_given() -> None:
    assert "Company policy" not in lean_prompt(REFUND, [], CATALOG)
    prompt = lean_prompt(REFUND, [], CATALOG, policy="Refund only to the original card.")
    assert prompt.endswith(
        "## Company policy (the skill's steps, rules and pitfalls must agree with it)\n"
        "Refund only to the original card."
    )
    system = lean_system()
    assert f"at most {MAX_STEP_WORDS} words" in system
    assert f"under {MAX_CHARS} characters" in system


def test_only_rewrites_the_named_skills_again(
    library: Path,  # noqa: F811 - the fixture
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    skills = [read_skill(p) for p in (library / "skills").glob("*.yaml")]
    originals = {str(s.skill_id): s for s in skills}
    redo = sorted(originals)[0]
    seen: list[str] = []

    def handler(request: TeacherRequest, schema: JsonSchema) -> JsonValue:
        found = re.search(r"Rewrite the skill '(\w+)'", request.prompt)
        assert found is not None
        seen.append(found.group(1))
        return _draft(originals[found.group(1)])

    def fake_teacher(settings: Settings) -> Teacher:
        return Teacher(FunctionTeacherBackend(handler))

    def fake_domain(name: str) -> Any:
        return DOMAIN

    monkeypatch.setattr(tau_lean, "build_teacher", fake_teacher)
    monkeypatch.setattr(tau_lean.tau, "load_domain", fake_domain)
    out = tmp_path / "lean"
    argv = ["--library", str(library), "--out", str(out), "--only", redo, "--max-chars", "9000"]
    assert tau_lean.main(argv) == 0
    assert seen == [redo]  # nothing else was rewritten
    lean = {p.stem: read_skill(p) for p in (out / "skills").glob("*.yaml")}
    assert set(lean) == set(originals)  # the others copied as they were
    assert tau_lean.is_lean(lean[redo])
    others = [s for sid, s in lean.items() if sid != redo]
    assert not any(tau_lean.is_lean(s) for s in others)
    config = json.loads((out / "config.json").read_text())
    assert config["lean_max_chars"] == 9000
    assert sorted(config["kept_original"]) == sorted(s.skill_id for s in others)
    seen.clear()
    assert tau_lean.main(argv) == 0
    assert seen == [redo]  # named again: rewritten again (answers come from the cache)


def test_the_size_limit_is_a_setting() -> None:
    draft = SkillDraft.model_validate(_draft(REFUND))
    loose = lean_check(REFUND, CATALOG, frozenset({"authenticate_customer"}), 8, max_chars=5000)
    assert loose(draft) == []
    tight = lean_check(REFUND, CATALOG, frozenset({"authenticate_customer"}), 8, max_chars=100)
    (problem,) = tight(draft)
    assert "at most 100" in problem
    assert "under 999 characters" in lean_system(8, 999)
