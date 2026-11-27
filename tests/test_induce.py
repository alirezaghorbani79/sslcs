import json
from pathlib import Path

import pytest

from sslcs import induce
from sslcs.adapters.datasets import banking77, bitext
from sslcs.adapters.skill_yaml import read_skill
from sslcs.application.budget import TaskUsage
from sslcs.application.induction.pipeline import InductionConfig, InductionResult
from sslcs.application.teacher import Teacher
from sslcs.config import Settings
from sslcs.domain.library import SkillLibrary
from sslcs.domain.tools import ToolCatalog
from sslcs.eval.coverage import CoverageReport, MappingScores, UnitIntent
from sslcs.eval.data import LabeledTicket
from sslcs.eval.splits import SplitFractions, stratified_split
from sslcs.ports.llm import Usage
from tests.application.induction.world import VOCABULARY, WorldTeacher, labeled_items
from tests.fakes import FunctionTeacherBackend, KeywordEmbedder


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FunctionTeacherBackend:
    fake = FunctionTeacherBackend(WorldTeacher())

    def fake_load(directory: Path) -> list[LabeledTicket]:
        return labeled_items()

    monkeypatch.setattr(bitext, "load", fake_load)

    def fake_teacher(settings: Settings) -> Teacher:
        return Teacher(fake)

    def fake_embedder(settings: Settings) -> KeywordEmbedder:
        return KeywordEmbedder(VOCABULARY)

    monkeypatch.setattr(induce, "build_teacher", fake_teacher)
    monkeypatch.setattr(induce, "build_embedder", fake_embedder)
    for name in ("RUNS_DIR", "SPLITS_DIR", "DATA_DIR"):
        monkeypatch.setenv(f"SSLCS_{name}", str(tmp_path / name.lower()))
    return fake


def test_end_to_end_run(
    backend: FunctionTeacherBackend, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = induce.main(
        [
            "--n",
            "6",
            "--seed",
            "1",
            "--gap-pool",
            "20",
            "--gap-sample",
            "10",
            "--threshold",
            "0.8",
            "--workers",
            "2",
            "--name",
            "toy",
        ]
    )
    assert code == 0
    run = tmp_path / "runs_dir" / "induction" / "toy"
    for name in ("config.json", "catalog.json", "induction.json", "coverage.json", "summary.md"):
        assert (run / name).exists(), name
    skill_files = sorted(p.stem for p in (run / "skills").glob("*.yaml"))
    assert skill_files
    assert {p.stem for p in (run / "skills").glob("*.md")} == set(skill_files)
    for stem in skill_files:
        assert read_skill(run / "skills" / f"{stem}.yaml").skill_id == stem

    coverage = CoverageReport.model_validate_json((run / "coverage.json").read_text())
    assert coverage.tickets == 18  # the whole dev split (20% of 90)
    assert coverage.intents_total == 3
    config = json.loads((run / "config.json").read_text())
    assert (config["n"], config["induction"]["route_threshold"]) == (6, 0.8)
    assert (tmp_path / "splits_dir" / "bitext.json").exists()
    out = capsys.readouterr().out
    assert "# Induction run `toy`" in out
    assert "run saved to" in out


def test_the_dataset_option_selects_the_corpus_and_is_recorded(
    backend: FunctionTeacherBackend, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded: list[Path] = []

    def fake_banking(directory: Path) -> list[LabeledTicket]:
        loaded.append(directory)
        return labeled_items()

    monkeypatch.setattr(banking77, "load", fake_banking)
    common = ["--n", "6", "--gap-rounds", "0", "--threshold", "0.8"]
    assert induce.main(["--dataset", "banking77", *common, "--name", "b"]) == 0
    assert loaded == [tmp_path / "data_dir" / "banking77"]
    run = tmp_path / "runs_dir" / "induction" / "b"
    assert json.loads((run / "config.json").read_text())["dataset"] == "banking77"
    assert induce.run_dataset(run) == "banking77"
    assert (tmp_path / "splits_dir" / "banking77.json").exists()
    with pytest.raises(SystemExit):
        induce.main(["--dataset", "unknown", *common])


def test_refine_option_is_recorded(backend: FunctionTeacherBackend, tmp_path: Path) -> None:
    common = ["--n", "6", "--gap-rounds", "0", "--threshold", "0.8"]
    assert induce.main([*common, "--discovery", "--refine", "--name", "r"]) == 0
    config = json.loads((tmp_path / "runs_dir" / "induction" / "r" / "config.json").read_text())
    induction = config["induction"]
    assert (induction["refine_groups"], induction["audit_groups"]) == (True, True)
    assert induce.main([*common, "--name", "plain"]) == 0
    plain = json.loads((tmp_path / "runs_dir" / "induction" / "plain" / "config.json").read_text())
    assert plain["induction"]["refine_groups"] is False


def test_labels_never_reach_the_teacher(backend: FunctionTeacherBackend) -> None:
    induce.main(["--n", "9", "--gap-pool", "30", "--threshold", "0.95", "--name", "leak"])
    assert backend.requests, "the teacher was never called"
    for request in backend.requests:
        for text in (request.system, request.prompt):
            assert "SECRET" not in text


def test_choose_tickets_is_disjoint_and_deterministic() -> None:
    splits = stratified_split(labeled_items(), SplitFractions(), seed=0)
    initial, pool = induce.choose_tickets(splits, 10, 20, seed=3)
    assert len(initial) == 10
    assert len(pool) == 20
    initial_ids = {i.ticket.ticket_id for i in initial}
    assert initial_ids.isdisjoint(i.ticket.ticket_id for i in pool)
    build_ids = {i.ticket.ticket_id for i in splits.build}
    assert initial_ids | {i.ticket.ticket_id for i in pool} <= build_ids
    assert induce.choose_tickets(splits, 10, 20, seed=3) == (initial, pool)
    _, capped = induce.choose_tickets(splits, 10, 10_000, seed=3)
    assert len(capped) == len(splits.build) - 10


def test_dev_limit(backend: FunctionTeacherBackend, tmp_path: Path) -> None:
    induce.main(["--n", "6", "--gap-rounds", "0", "--dev-limit", "5", "--name", "small"])
    run = tmp_path / "runs_dir" / "induction" / "small"
    assert CoverageReport.model_validate_json((run / "coverage.json").read_text()).tickets == 5


def test_discovery_flag(backend: FunctionTeacherBackend, tmp_path: Path) -> None:
    induce.main(["--n", "9", "--gap-rounds", "0", "--name", "plain"])
    induce.main(["--n", "9", "--gap-rounds", "0", "--discovery", "--name", "disc"])
    runs = tmp_path / "runs_dir" / "induction"
    plain = json.loads((runs / "plain" / "config.json").read_text())["induction"]
    disc = json.loads((runs / "disc" / "config.json").read_text())["induction"]
    assert (plain["audit_groups"], plain["place_leftovers"]) == (False, False)
    assert (disc["audit_groups"], disc["place_leftovers"]) == (True, True)
    tasks = [r.task for r in backend.requests]
    assert "audit_group" in tasks  # the discovery run audited its groups


def test_summary_lists_missing_intents() -> None:
    result = InductionResult(
        library=SkillLibrary(),
        catalog=ToolCatalog(),
        rounds=(),
        used_tickets=(),
        teacher_usage={
            "write_skill": TaskUsage(
                calls=2,
                cached_calls=1,
                usage=Usage(cost_usd=0.5),
                cached_usage=Usage(cost_usd=0.25),
            )
        },
    )
    scores = MappingScores(
        intents_covered=0,
        missing_intents=("a", "b"),
        coverage_at={1: 0.5, 3: 0.75},
        mrr=0.6,
        per_intent_coverage={},
    )
    coverage = CoverageReport(
        tickets=10,
        threshold=0.8,
        unrouted_rate=0.1,
        units=0,
        intents_total=2,
        lenient_share=0.3,
        strict=scores,
        lenient=scores.model_copy(update={"intents_covered": 2, "missing_intents": ()}),
        unit_intents={
            "s": UnitIntent(unit_id="s", intent="a", intents=("a", "b"), purity=0.5, evidence=2)
        },
    )
    config = induce.RunConfig(
        name="x",
        dataset="bitext",
        n=5,
        seed=0,
        gap_pool=10,
        dev_limit=None,
        teacher_model="m",
        embed_model="e",
        induction=InductionConfig(),
    )
    text = induce.summary(config, result, coverage)
    assert "- teacher calls: 3 (2 made now, 1 replayed from cache)" in text
    assert "cost of producing this library $0.75 (spent by this run $0.50)" in text
    assert "| mapping | intents covered | Coverage@1 | Coverage@3 | MRR |" in text
    assert "| strict | 0/2 | 0.500 | 0.750 | 0.600 |" in text
    assert "| lenient | 2/2 | 0.500 | 0.750 | 0.600 |" in text
    assert "Missing intents (strict): a, b" in text
    assert "Missing intents (lenient)" not in text
    assert "| s | a | 0.50 | a, b | 2 |" in text
    assert "at least 30% of a skill's evidence" in text
