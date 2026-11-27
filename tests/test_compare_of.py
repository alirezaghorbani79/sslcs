import json
import re
from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import JsonValue

from sslcs import compare_of, induce
from sslcs.adapters.datasets import bitext
from sslcs.application.teacher import Teacher
from sslcs.config import Settings
from sslcs.eval.data import LabeledTicket
from sslcs.ports.llm import JsonSchema, Message, TeacherRequest
from tests.application.induction.world import VOCABULARY, WorldTeacher, labeled_items
from tests.fakes import FunctionChat, FunctionTeacherBackend, KeywordEmbedder

KEYWORDS = ("cancel", "refund", "password")


def _keyword(text: str) -> str:
    return next((k for k in KEYWORDS if k in text.lower()), "other")


def oracle_answer(prompt: str) -> JsonValue:
    """What a sensible model answers to each Orchestration-Free prompt."""
    customer = re.search(r"Customer: '([^']*)'", prompt)
    if "Which domain" in prompt:
        return {"domain": "SECRET_CATEGORY"}
    if "abstract intent" in prompt:
        assert customer is not None
        return {"intent": f"Handle {_keyword(customer.group(1))} request"}
    if "Which node type" in prompt:
        return {"node_type": "action"}
    raise AssertionError(prompt)


def chat_handler(messages: Sequence[Message]) -> str:
    prompt = messages[-1].content
    if "Which handler fits?" in prompt:
        message = re.search(r"Customer message: '([^']*)'", prompt)
        assert message is not None
        keyword = _keyword(message.group(1))
        handlers = re.findall(r"^- (\S+): (.*)$", prompt, flags=re.MULTILINE)
        match = next((h for h, text in handlers if keyword in text.lower()), "none")
        return json.dumps({"handler": match})
    return json.dumps(oracle_answer(prompt))


@pytest.fixture
def ours(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    world = WorldTeacher()

    def handler(request: TeacherRequest, schema: JsonSchema) -> JsonValue:
        if request.task.startswith("of_"):
            return oracle_answer(request.prompt)
        return world(request, schema)

    backend = FunctionTeacherBackend(handler)

    def fake_load(directory: Path) -> list[LabeledTicket]:
        return labeled_items()

    def fake_teacher(settings: Settings) -> Teacher:
        return Teacher(backend)

    def fake_embedder(settings: Settings) -> KeywordEmbedder:
        return KeywordEmbedder(VOCABULARY)

    def fake_executor(settings: Settings, model: str | None = None) -> FunctionChat:
        return FunctionChat(chat_handler)

    monkeypatch.setattr(bitext, "load", fake_load)
    for module in (induce, compare_of):
        monkeypatch.setattr(module, "build_teacher", fake_teacher)
        monkeypatch.setattr(module, "build_embedder", fake_embedder)
    monkeypatch.setattr(compare_of, "build_executor", fake_executor)
    for name in ("RUNS_DIR", "SPLITS_DIR", "DATA_DIR"):
        monkeypatch.setenv(f"SSLCS_{name}", str(tmp_path / name.lower()))
    induce.main(["--n", "9", "--gap-pool", "20", "--threshold", "0.8", "--name", "base"])
    return tmp_path / "runs_dir" / "induction" / "base"


@pytest.mark.parametrize("oracle", ["local", "teacher"])
def test_comparison_end_to_end(
    ours: Path, tmp_path: Path, oracle: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code = compare_of.main(
        ["--ours", str(ours), "--oracle", oracle, "--umr-sample", "6", "--name", f"cmp-{oracle}"]
    )
    assert code == 0
    out_dir = tmp_path / "runs_dir" / "baselines" / "orchestration_free" / f"cmp-{oracle}"
    for name in ("comparison.json", "flowchart.json", "flowchart.mmd", "summary.md"):
        assert (out_dir / name).exists(), name
    result = compare_of.Comparison.model_validate_json((out_dir / "comparison.json").read_text())
    assert result.config.oracle == oracle
    assert result.selected_dialogues == 3  # WDIC: one labelled dialogue per intent
    assert result.flowchart_nodes == 3
    of = result.orchestration_free
    assert of.uses_labels
    assert not result.ours.uses_labels
    assert of.tickets_read == 3
    assert of.coverage.tickets == result.ours.coverage.tickets == 18
    assert of.coverage.lenient.intents_covered == 3
    assert of.llm_matching is not None
    assert of.llm_matching.tickets == 6
    assert result.ours.llm_matching is not None
    ours_cov1 = result.ours.coverage.lenient.coverage_at[1]
    of_cov1 = of.coverage.lenient.coverage_at[1]
    assert result.competitive == (ours_cov1 >= of_cov1 - compare_of.COMPETITIVE_MARGIN)
    mermaid = (out_dir / "flowchart.mmd").read_text()
    assert mermaid.startswith("flowchart TD")
    assert "Handle cancel request" in mermaid
    text = capsys.readouterr().out
    assert "Orchestration-Free comparison" in text
    assert "CPC is not applicable" in text
    assert "LLM matching (ours, " in text
    assert text.count("# Orchestration-Free comparison") == 2  # printed before and after matching


def test_without_llm_matching(ours: Path, tmp_path: Path) -> None:
    compare_of.main(["--ours", str(ours), "--umr-sample", "0"])
    out_dir = tmp_path / "runs_dir" / "baselines" / "orchestration_free" / "base-of-local-wdic-s0"
    result = compare_of.Comparison.model_validate_json((out_dir / "comparison.json").read_text())
    assert result.ours.llm_matching is None
    assert "n/a | n/a" in (out_dir / "summary.md").read_text()


def test_of_dialogues_and_dialogue_shape() -> None:
    items = labeled_items()
    selected = compare_of.of_dialogues(items, seed=0)
    assert sorted(i.intent for i in selected) == sorted({i.intent for i in items})
    dialogue = compare_of.as_dialogue(selected[0])
    assert dialogue.pairs == ((selected[0].ticket.text, "(no reply)"),)
    with_reply = selected[0].model_copy(update={"response": "Sure."})
    assert compare_of.as_dialogue(with_reply).pairs[0][1] == "Sure."


def test_same_tickets_selection(ours: Path, tmp_path: Path) -> None:
    compare_of.main(
        ["--ours", str(ours), "--selection", "same-tickets", "--umr-sample", "0", "--name", "same"]
    )
    out_dir = tmp_path / "runs_dir" / "baselines" / "orchestration_free" / "same"
    result = compare_of.Comparison.model_validate_json((out_dir / "comparison.json").read_text())
    report = induce.InductionReport.model_validate_json((ours / "induction.json").read_text())
    assert result.config.selection == "same-tickets"
    assert result.selected_dialogues == len(report.used_tickets)
    assert result.orchestration_free.tickets_read == result.ours.tickets_read
    assert result.flowchart_nodes == 3  # same descriptor per keyword -> nodes are reused
    assert "(selection: same-tickets)" in (out_dir / "summary.md").read_text()
