from pathlib import Path

import pytest

from sslcs import baseline_sweep, induce, reroute
from sslcs.adapters.datasets import bitext
from sslcs.application.routing import RouterConfig
from sslcs.application.routing_setup import RoutingSetup
from sslcs.application.teacher import Teacher
from sslcs.config import Settings
from sslcs.eval.baselines import METHODS, OURS, MethodScore, RunComparison, score_methods
from sslcs.eval.coverage import CoverageReport
from sslcs.eval.data import LabeledTicket
from sslcs.eval.paired import McNemar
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
def runs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Two finished induction runs made with fakes; returns ``runs_dir``."""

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
    monkeypatch.setattr(reroute, "SETUPS", {"emb": EMBED})
    monkeypatch.setattr(baseline_sweep, "build_route_embedder", fake_embedder)
    monkeypatch.setattr(baseline_sweep, "EMBEDDING_SETUPS", {"emb": EMBED})
    for name in ("RUNS_DIR", "SPLITS_DIR", "DATA_DIR"):
        monkeypatch.setenv(f"SSLCS_{name}", str(tmp_path / name.lower()))
    common = ["--gap-pool", "20", "--gap-sample", "10", "--threshold", "0.8"]
    assert induce.main(["--n", "12", "--seed", "1", "--name", A, *common]) == 0
    assert induce.main(["--n", "15", "--seed", "2", "--dev-limit", "6", "--name", B, *common]) == 0
    return tmp_path / "runs_dir"


def _result(runs: Path, run: str) -> RunComparison:
    path = runs / "baselines" / "label-free" / "emb" / f"{run}.json"
    return RunComparison.model_validate_json(path.read_text())


def test_every_method_is_scored_and_ours_matches_the_reroute_evaluation(runs: Path) -> None:
    assert baseline_sweep.main(["--setup", "emb"]) == 0
    assert reroute.main(["--setup", "emb"]) == 0
    for run, n, seed in ((A, 12, 1), (B, 15, 2)):
        result = _result(runs, run)
        assert (result.n, result.seed) == (n, seed)
        assert [m.method for m in result.methods] == list(METHODS)
        ours = result.score(OURS)
        rerouted = CoverageReport.model_validate_json(
            (runs / "induction" / run / "coverage-emb.json").read_text()
        )
        # same library, tickets, router and mapping as the reroute evaluation
        assert ours.lenient_at_1 == rerouted.lenient.coverage_at[1]
        assert ours.strict_at_1 == rerouted.strict.coverage_at[1]
        assert ours.vs_ours_lenient is None
        kmeans = result.score("kmeans")
        assert kmeans.units == result.skills  # budget-matched number of clusters
        assert result.score("kmeans-bm25").units == kmeans.units  # same clusters, keyword routing
        assert result.score("ours-bm25").units == ours.units
        assert result.score("singleton").units == n
        assert result.score("labelled").uses_labels
        assert not kmeans.uses_labels
        assert kmeans.vs_ours_lenient is not None
        tickets_scored = (
            kmeans.vs_ours_lenient.both
            + kmeans.vs_ours_lenient.only_first
            + kmeans.vs_ours_lenient.only_second
            + kmeans.vs_ours_lenient.neither
        )
        assert tickets_scored == rerouted.tickets  # the run's dev limit is kept
        # partition scores of every grouping of the sample (not of the labelled reference)
        assert result.score("labelled").partition is None
        for method in METHODS:
            partition = result.score(method).partition
            if method != "labelled":
                assert partition is not None
                assert partition.tickets == n
        singleton = result.score("singleton").partition
        assert singleton is not None
        assert (singleton.groups, singleton.homogeneity) == (n, 1.0)
        assert result.score("ours-evidence").partition == ours.partition  # same grouping
        assert result.score("kmeans-bm25").partition == kmeans.partition


def test_results_are_resumable_and_aggregated(
    runs: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert baseline_sweep.main(["--setup", "emb"]) == 0
    path = runs / "baselines" / "label-free" / "emb" / f"{A}.json"
    stamp = path.stat().st_mtime_ns
    capsys.readouterr()
    assert baseline_sweep.main(["--setup", "emb"]) == 0
    out = capsys.readouterr().out
    assert "0 of 2 runs to evaluate" in out
    assert path.stat().st_mtime_ns == stamp
    for expected in ("## N = 12", "| kmeans |", "| labelled * |", "| ours-evidence (ablation) |"):
        assert expected in out
    assert "| ACC | NMI | ARI |" in out
    labelled_row = next(line for line in out.splitlines() if line.startswith("| labelled * |"))
    assert labelled_row.endswith("| - | - | - |")
    analysis = baseline_sweep.BaselineAnalysis.model_validate_json(
        (runs / "aggregate" / "baselines-sweep-emb" / "analysis.json").read_text()
    )
    assert [s.n for s in analysis.sizes] == [12, 15]
    assert [m.method for m in analysis.sizes[0].methods] == list(METHODS)
    assert baseline_sweep.main(["--setup", "emb", "--analyse"]) == 0
    assert baseline_sweep.main(["--setup", "emb", "--force"]) == 0
    assert "2 of 2 runs to evaluate" in capsys.readouterr().out


def test_significance_tally_counts_direction() -> None:
    def score(method: str, first: int, second: int, p: float) -> MethodScore:
        test = McNemar(both=0, only_first=first, only_second=second, neither=0, p_value=p)
        return MethodScore(
            method=method,
            units=1,
            uses_labels=False,
            lenient_at_1=0.5,
            strict_at_1=0.5,
            lenient_at_3=0.5,
            mrr_lenient=0.5,
            intents_covered=1,
            vs_ours_lenient=None if method == OURS else test,
            vs_ours_strict=None if method == OURS else test,
        )

    def run(seed: int, first: int, second: int, p: float) -> RunComparison:
        return RunComparison(
            run=f"sweep-n5-s{seed}",
            n=5,
            seed=seed,
            skills=1,
            auto_k=2,
            methods=tuple(score(m, first, second, p) for m in METHODS),
        )

    (size,) = baseline_sweep.summarize([run(0, 9, 1, 0.01), run(1, 1, 9, 0.01), run(2, 9, 1, 0.5)])
    kmeans = next(m for m in size.methods if m.method == "kmeans")
    assert (kmeans.better_lenient, kmeans.worse_lenient) == (1, 1)  # the p = 0.5 run is a tie
    assert (kmeans.better_strict, kmeans.worse_strict) == (1, 1)
    assert size.seeds == (0, 1, 2)


def test_results_saved_before_partition_scores_still_load_and_summarise() -> None:
    old = MethodScore(
        method="kmeans",
        units=1,
        uses_labels=False,
        lenient_at_1=0.5,
        strict_at_1=0.5,
        lenient_at_3=0.5,
        mrr_lenient=0.5,
        intents_covered=1,
    ).model_dump(mode="json")
    del old["partition"]
    restored = MethodScore.model_validate(old)
    assert restored.partition is None
    run = RunComparison(
        run="sweep-n5-s0",
        n=5,
        seed=0,
        skills=1,
        auto_k=2,
        methods=tuple(restored.model_copy(update={"method": m}) for m in METHODS),
    )
    (size,) = baseline_sweep.summarize([run])
    assert all(m.ari == () for m in size.methods)
    text = baseline_sweep.summary(
        baseline_sweep.BaselineAnalysis(prefix="sweep", setup="emb", sizes=(size,))
    )
    assert "| kmeans | 1 ± 0 | 0.500 ± 0.000 | 0.500 ± 0.000 | 0/0 | 0/0 | - | - | - |" in text


def test_paired_scoring_needs_ours_among_the_methods() -> None:
    with pytest.raises(ValueError, match="must be among the methods"):
        score_methods(("kmeans",), {}, {}, sample=[], dev=[], all_intents=[])
