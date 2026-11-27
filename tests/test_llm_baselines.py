from pathlib import Path

import pytest

from sslcs import baseline_sweep, induce, llm_baselines, reroute
from sslcs.adapters.datasets import bitext
from sslcs.application.routing import RouterConfig
from sslcs.application.routing_setup import RoutingSetup
from sslcs.application.teacher import Teacher
from sslcs.baseline_sweep import BaselineAnalysis
from sslcs.config import Settings
from sslcs.eval.baselines import OURS, RunComparison
from sslcs.eval.data import LabeledTicket
from sslcs.llm_baselines import LLM_METHODS, LlmRunComparison
from tests.application.induction.world import VOCABULARY, WorldTeacher, labeled_items
from tests.fakes import FunctionTeacherBackend, KeywordEmbedder

A, B = "sweep-n12-s1", "sweep-n15-s2"
EMBED = RoutingSetup(
    name="emb",
    embed_model="keyword",
    router=RouterConfig(top_k=3, max_exemplars=50),
    route_threshold=0.5,
)


@pytest.fixture
def backend() -> FunctionTeacherBackend:
    return FunctionTeacherBackend(WorldTeacher())


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, backend: FunctionTeacherBackend) -> Path:
    """Two finished induction runs made with fakes; returns ``runs_dir``."""

    def fake_load(directory: Path) -> list[LabeledTicket]:
        return labeled_items()

    def fake_teacher(settings: Settings) -> Teacher:
        return Teacher(backend)

    def fake_embedder(settings: Settings | RoutingSetup) -> KeywordEmbedder:
        return KeywordEmbedder(VOCABULARY)

    monkeypatch.setattr(bitext, "load", fake_load)
    monkeypatch.setattr(induce, "build_teacher", fake_teacher)
    monkeypatch.setattr(induce, "build_embedder", fake_embedder)
    monkeypatch.setattr(baseline_sweep, "build_route_embedder", fake_embedder)
    monkeypatch.setattr(baseline_sweep, "EMBEDDING_SETUPS", {"emb": EMBED})
    monkeypatch.setattr(llm_baselines, "build_teacher", fake_teacher)
    monkeypatch.setattr(llm_baselines, "build_route_embedder", fake_embedder)
    monkeypatch.setattr(llm_baselines, "EMBEDDING_SETUPS", {"emb": EMBED})
    monkeypatch.setattr(reroute, "SETUPS", {"emb": EMBED})
    for name in ("RUNS_DIR", "SPLITS_DIR", "DATA_DIR"):
        monkeypatch.setenv(f"SSLCS_{name}", str(tmp_path / name.lower()))
    common = ["--gap-pool", "20", "--gap-sample", "10", "--threshold", "0.8"]
    assert induce.main(["--n", "12", "--seed", "1", "--name", A, *common]) == 0
    assert induce.main(["--n", "15", "--seed", "2", "--dev-limit", "6", "--name", B, *common]) == 0
    return tmp_path / "runs_dir"


def _result(runs: Path, run: str) -> LlmRunComparison:
    path = runs / "baselines" / "llm" / "emb" / f"{run}.json"
    return LlmRunComparison.model_validate_json(path.read_text())


def test_every_llm_baseline_is_scored_like_the_label_free_ones(
    runs: Path, backend: FunctionTeacherBackend
) -> None:
    induced = len(backend.requests)
    assert llm_baselines.main(["--setup", "emb"]) == 0
    assert baseline_sweep.main(["--setup", "emb"]) == 0
    for run, n, seed in ((A, 12, 1), (B, 15, 2)):
        result = _result(runs, run)
        assert (result.n, result.seed) == (n, seed)
        assert [m.method for m in result.methods] == list(LLM_METHODS)
        label_free = RunComparison.model_validate_json(
            (runs / "baselines" / "label-free" / "emb" / f"{run}.json").read_text()
        )
        for method in (OURS, "ours-evidence"):  # the same routing and scoring in both commands
            assert result.score(method) == label_free.score(method)
        llm_intent = result.score("llm-intent")
        assert llm_intent.vs_ours_lenient is not None
        assert llm_intent.partition is not None
        assert llm_intent.partition.ari == 1.0  # the scripted teacher groups by keyword
        idas = result.score("idas")
        assert idas.units == result.skills  # k = the run's number of skills
        assert 1 <= result.idas_neighbours <= 10
        assert result.score("idas-auto").units == result.idas_auto_k >= 2
        assert result.teacher_cost_usd == 0.0  # the fake teacher reports no cost
    tasks = {r.task for r in backend.requests[induced:]}
    assert tasks == {"intent_grouping", "idas_prototypes", "idas_labels"}
    for request in backend.requests[induced:]:
        assert "SECRET" not in request.system + request.prompt  # never a label


def test_results_are_resumable_filterable_and_aggregated(
    runs: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert llm_baselines.main(["--setup", "emb", "--runs", A]) == 0
    assert "1 of 1 runs to evaluate" in capsys.readouterr().out
    path = runs / "baselines" / "llm" / "emb" / f"{A}.json"
    stamp = path.stat().st_mtime_ns
    assert llm_baselines.main(["--setup", "emb"]) == 0
    out = capsys.readouterr().out
    assert "1 of 2 runs to evaluate" in out
    assert path.stat().st_mtime_ns == stamp
    assert "# LLM intent-discovery baselines on the sweep" in out
    assert "| llm-intent |" in out
    assert "| ours-evidence (ablation) |" in out
    aggregate = runs / "aggregate" / "llm-baselines-sweep-emb"
    analysis = BaselineAnalysis.model_validate_json((aggregate / "analysis.json").read_text())
    assert [s.n for s in analysis.sizes] == [12, 15]
    assert [m.method for m in analysis.sizes[0].methods] == list(LLM_METHODS)
    assert "Teacher cost of the baselines: $0.00" in (aggregate / "summary.md").read_text()
    assert llm_baselines.main(["--setup", "emb", "--analyse"]) == 0
    assert llm_baselines.main(["--setup", "emb", "--force"]) == 0
    assert "2 of 2 runs to evaluate" in capsys.readouterr().out
