import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest

from sslcs import induce, reroute, sweep_analysis
from sslcs.adapters.datasets import bitext
from sslcs.application.rerank import RerankConfig
from sslcs.application.routing import RouterConfig
from sslcs.application.routing_setup import RoutingSetup
from sslcs.application.teacher import Teacher
from sslcs.config import Settings
from sslcs.eval.coverage import CoverageReport
from sslcs.eval.data import LabeledTicket
from sslcs.eval.merges import IntentMerges
from tests.application.induction.world import VOCABULARY, WorldTeacher, labeled_items
from tests.fakes import FunctionTeacherBackend, KeywordEmbedder

A, B = "sweep-n6-s1", "sweep-n9-s2"
V1_KEYWORD = RoutingSetup(name="v1", embed_model="keyword", route_threshold=0.8)
SAME = RoutingSetup(name="same", embed_model="keyword", route_threshold=0.8)
"""The router the induction run itself evaluated with."""
RICH = RoutingSetup(
    name="rich",
    embed_model="keyword",
    router=RouterConfig(top_k=3, max_exemplars=50),
    rerank=RerankConfig(margin=1.0),
    route_threshold=0.5,
)


class FirstChoice:
    def __init__(self) -> None:
        self.calls = 0

    def choose(self, text: str, summaries: Sequence[str]) -> int | None:
        self.calls += 1
        return 0


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Two finished induction runs made with fakes; returns ``runs_dir/induction``."""

    def fake_load(directory: Path) -> list[LabeledTicket]:
        return labeled_items()

    def fake_teacher(settings: Settings) -> Teacher:
        return Teacher(FunctionTeacherBackend(WorldTeacher()))

    def fake_embedder(settings: Settings | RoutingSetup) -> KeywordEmbedder:
        return KeywordEmbedder(VOCABULARY)

    monkeypatch.setattr(bitext, "load", fake_load)
    monkeypatch.setattr(induce, "build_teacher", fake_teacher)
    monkeypatch.setattr(induce, "build_embedder", fake_embedder)
    monkeypatch.setattr(reroute, "build_route_embedder", fake_embedder)
    monkeypatch.setattr(reroute, "SETUPS", {"same": SAME, "rich": RICH})
    monkeypatch.setattr(sweep_analysis, "build_route_embedder", fake_embedder)
    monkeypatch.setattr(sweep_analysis, "SETUPS", {"v1": V1_KEYWORD, "same": SAME, "rich": RICH})
    for name in ("RUNS_DIR", "SPLITS_DIR", "DATA_DIR"):
        monkeypatch.setenv(f"SSLCS_{name}", str(tmp_path / name.lower()))
    common = ["--gap-pool", "20", "--gap-sample", "10", "--threshold", "0.8"]
    assert induce.main(["--n", "6", "--seed", "1", "--name", A, *common]) == 0
    assert induce.main(["--n", "9", "--seed", "2", "--dev-limit", "5", "--name", B, *common]) == 0
    return tmp_path / "runs_dir" / "induction"


def _coverage(path: Path) -> CoverageReport:
    return CoverageReport.model_validate_json(path.read_text())


def test_the_induction_router_reproduces_the_saved_coverage(runs: Path) -> None:
    assert reroute.main(["--setup", "same"]) == 0
    for run in (A, B):
        assert _coverage(runs / run / "coverage-same.json") == _coverage(
            runs / run / "coverage.json"
        )
    cost = reroute.RoutingCost.model_validate_json((runs / B / "routing-same.json").read_text())
    assert (cost.run, cost.setup, cost.tickets) == (B, SAME, 5)  # the run's dev limit is kept
    assert (cost.reranked, cost.reranker_calls) == (0, 0)


def test_a_richer_setup_uses_evidence_and_the_reranker(
    runs: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reranker = FirstChoice()

    def fake_reranker(settings: Settings) -> FirstChoice:
        return reranker

    monkeypatch.setattr(reroute, "build_reranker", fake_reranker)
    assert reroute.main(["--setup", "rich", "--runs", A]) == 0
    assert not (runs / B / "coverage-rich.json").exists()
    coverage = _coverage(runs / A / "coverage-rich.json")
    original = _coverage(runs / A / "coverage.json")
    assert coverage.unit_intents == original.unit_intents  # same library, same mapping
    assert coverage.threshold == 0.5
    cost = reroute.RoutingCost.model_validate_json((runs / A / "routing-rich.json").read_text())
    assert cost.reranker_calls == reranker.calls == coverage.tickets  # margin 1.0: every ticket
    assert cost.reranked == 0  # the fake always confirms the embedding choice
    assert "setup rich: 1 of 1 runs to evaluate" in capsys.readouterr().out


def test_existing_results_are_kept_unless_forced(
    runs: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reroute.main(["--setup", "same"])
    marker = runs / A / "coverage-same.json"
    stamp = marker.stat().st_mtime_ns
    capsys.readouterr()
    assert reroute.main(["--setup", "same"]) == 0
    assert "0 of 2 runs to evaluate" in capsys.readouterr().out
    assert marker.stat().st_mtime_ns == stamp
    assert reroute.main(["--setup", "same", "--force"]) == 0
    assert "2 of 2 runs to evaluate" in capsys.readouterr().out


def test_only_complete_runs_are_evaluated(runs: Path) -> None:
    (runs / "half-written").mkdir()
    (runs / "half-written" / "config.json").write_text("{}")
    assert not reroute.is_run(runs / "half-written")
    assert reroute.is_run(runs / A)
    assert reroute.main(["--setup", "same"]) == 0
    assert not (runs / "half-written" / "coverage-same.json").exists()


def test_sweep_analysis_judges_the_chosen_setup(runs: Path) -> None:
    assert sweep_analysis.main([]) == 0  # v1: the saved coverage.json
    v1 = sweep_analysis.SweepAnalysis.model_validate_json(
        (runs.parent / "aggregate" / "sweep" / "analysis.json").read_text()
    )
    assert v1.setup == "v1"
    assert [s.n for s in v1.sizes] == [6, 9]
    assert sweep_analysis.main(["--setup", "same"]) == 0
    missing = sweep_analysis.SweepAnalysis.model_validate_json(
        (runs.parent / "aggregate" / "sweep-same" / "analysis.json").read_text()
    )
    assert missing.sizes == ()  # not rerouted yet: nothing to judge
    reroute.main(["--setup", "same"])
    assert sweep_analysis.main(["--setup", "same"]) == 0
    same = sweep_analysis.SweepAnalysis.model_validate_json(
        (runs.parent / "aggregate" / "sweep-same" / "analysis.json").read_text()
    )
    assert same.setup == "same"
    assert same.sizes == v1.sizes  # same router as induction: identical judgement
    assert (
        "Runs: `sweep-*` · routing setup: `same`"
        in (runs.parent / "aggregate" / "sweep-same" / "summary.md").read_text()
    )


def _use_reranker(monkeypatch: pytest.MonkeyPatch, reranker: "FirstChoice | StopAfter") -> None:
    def build(settings: Settings) -> FirstChoice | StopAfter:
        return reranker

    monkeypatch.setattr(reroute, "build_reranker", build)


class StopAfter:
    """Answers like ``FirstChoice`` but raises ``KeyboardInterrupt`` after ``limit`` answers."""

    def __init__(self, limit: int) -> None:
        self.calls = 0
        self.limit = limit

    def choose(self, text: str, summaries: Sequence[str]) -> int | None:
        if self.calls == self.limit:
            raise KeyboardInterrupt
        self.calls += 1
        return 0


def test_an_interrupted_run_resumes_from_its_decision_log(
    runs: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    reference = FirstChoice()
    _use_reranker(monkeypatch, reference)
    reroute.main(["--setup", "rich", "--runs", A])
    expected = _coverage(runs / A / "coverage-rich.json")
    for name in ("coverage-rich.json", "routing-rich.json", "rerank-rich.jsonl"):
        (runs / A / name).unlink()

    stopping = StopAfter(limit=3)
    _use_reranker(monkeypatch, stopping)
    with pytest.raises(KeyboardInterrupt):
        reroute.main(["--setup", "rich", "--runs", A])
    assert not (runs / A / "coverage-rich.json").exists()
    capsys.readouterr()
    reroute.main(["--setup", "rich", "--status"])
    assert f"{A}: partial (3 re-ranking decisions saved)" in capsys.readouterr().out

    resumed = FirstChoice()
    _use_reranker(monkeypatch, resumed)
    reroute.main(["--setup", "rich", "--runs", A])
    assert _coverage(runs / A / "coverage-rich.json") == expected
    assert resumed.calls == reference.calls - 3  # the saved decisions were not asked again
    cost = reroute.RoutingCost.model_validate_json((runs / A / "routing-rich.json").read_text())
    assert (cost.reranker_calls, cost.reranker_cached) == (reference.calls, 3)
    assert f"{A}: started (3 saved decisions)" in capsys.readouterr().out


def test_status_lists_every_run(runs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    reroute.main(["--setup", "same", "--runs", A])
    capsys.readouterr()
    assert reroute.main(["--setup", "same", "--status"]) == 0
    out = capsys.readouterr().out
    assert f"{A}: done" in out
    assert f"{B}: not started" in out
    assert "setup same: 1 of 2 runs done" in out
    assert not (runs / B / "coverage-same.json").exists()  # --status evaluates nothing


def test_sweep_analysis_keeps_run_families_apart(runs: Path) -> None:
    for name in (A, B):  # a second family: the same runs under another prefix
        shutil.copytree(runs / name, runs / name.replace("sweep-", "sweep4b-"))
    assert sweep_analysis.main(["--prefix", "sweep4b"]) == 0
    family = sweep_analysis.SweepAnalysis.model_validate_json(
        (runs.parent / "aggregate" / "sweep4b" / "analysis.json").read_text()
    )
    assert family.runs == "sweep4b"
    assert [s.n for s in family.sizes] == [6, 9]
    assert sweep_analysis.main([]) == 0
    plain = sweep_analysis.SweepAnalysis.model_validate_json(
        (runs.parent / "aggregate" / "sweep" / "analysis.json").read_text()
    )
    assert plain.runs == "sweep"
    assert plain.sizes == family.sizes  # identical runs, analysed separately


def test_merged_gold_reuses_the_saved_reranking_decisions(
    runs: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first = FirstChoice()
    _use_reranker(monkeypatch, first)
    reroute.main(["--setup", "rich", "--runs", A])
    plain = _coverage(runs / A / "coverage-rich.json")
    merges = IntentMerges(
        dataset="bitext", groups=(("SECRET_INTENT_CANCEL", "SECRET_INTENT_REFUND"),), blind=True
    )
    path = tmp_path / "procedures.json"
    path.write_text(merges.model_dump_json())
    again = FirstChoice()
    _use_reranker(monkeypatch, again)
    capsys.readouterr()
    assert reroute.main(["--setup", "rich", "--runs", A, "--merges", str(path)]) == 0
    assert again.calls == 0  # every decision replayed from rerank-rich.jsonl
    merged = _coverage(runs / A / "coverage-rich+procedures.json")
    assert (merged.tickets, merged.intents_total) == (plain.tickets, 2)
    assert merged.strict.coverage_at[1] >= plain.strict.coverage_at[1]
    assert "setup rich+procedures: 1 of 1 runs to evaluate" in capsys.readouterr().out
    reroute.main(["--setup", "rich", "--merges", str(path), "--status"])
    out = capsys.readouterr().out
    assert f"{A}: done" in out
    assert f"{B}: not started" in out
    assert "setup rich+procedures: 1 of 2 runs done" in out
