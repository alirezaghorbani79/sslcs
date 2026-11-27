from pathlib import Path

import pytest

from sslcs import baseline_sweep, induce, llm_baselines, merges, reroute
from sslcs.adapters.datasets import banking77, bitext, registry
from sslcs.application.routing import RouterConfig
from sslcs.application.routing_setup import RoutingSetup
from sslcs.application.teacher import Teacher
from sslcs.config import Settings
from sslcs.eval.baselines import RunComparison
from sslcs.eval.coverage import CoverageReport
from sslcs.eval.data import LabeledTicket
from sslcs.eval.merges import IntentMerges
from sslcs.eval.naming import TEST_NOTE
from sslcs.llm_baselines import LlmRunComparison
from tests.application.induction.world import VOCABULARY, WorldTeacher, labeled_items
from tests.fakes import FunctionTeacherBackend, KeywordEmbedder

A, B = "sweep-n12-s1", "sweep-n15-s2"
EMBED = RoutingSetup(
    name="emb",
    embed_model="keyword",
    router=RouterConfig(top_k=3, max_exemplars=50),
    route_threshold=0.5,
)
CANCEL_REFUND = IntentMerges(
    dataset="bitext",
    groups=(("SECRET_INTENT_REFUND", "SECRET_INTENT_CANCEL"),),
    annotator="tester",
    blind=True,
)


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Settings:
    def fake_load(directory: Path) -> list[LabeledTicket]:
        return labeled_items()

    def fake_teacher(settings: Settings) -> Teacher:
        return Teacher(FunctionTeacherBackend(WorldTeacher()))

    def fake_embedder(settings: Settings | RoutingSetup) -> KeywordEmbedder:
        return KeywordEmbedder(VOCABULARY)

    monkeypatch.setattr(bitext, "load", fake_load)
    monkeypatch.setattr(banking77, "load", fake_load)
    monkeypatch.setattr(induce, "build_teacher", fake_teacher)
    monkeypatch.setattr(induce, "build_embedder", fake_embedder)
    for module in (baseline_sweep, llm_baselines):
        monkeypatch.setattr(module, "build_route_embedder", fake_embedder)
        monkeypatch.setattr(module, "EMBEDDING_SETUPS", {"emb": EMBED})
    monkeypatch.setattr(llm_baselines, "build_teacher", fake_teacher)
    monkeypatch.setattr(reroute, "build_route_embedder", fake_embedder)
    monkeypatch.setattr(reroute, "SETUPS", {"emb": EMBED})
    for name in ("RUNS_DIR", "SPLITS_DIR", "DATA_DIR", "MERGES_DIR"):
        monkeypatch.setenv(f"SSLCS_{name}", str(tmp_path / name.lower()))
    return Settings()


@pytest.fixture
def runs(settings: Settings) -> Path:
    common = ["--gap-pool", "20", "--gap-sample", "10", "--threshold", "0.8"]
    assert induce.main(["--n", "12", "--seed", "1", "--name", A, *common]) == 0
    assert induce.main(["--n", "15", "--seed", "2", "--dev-limit", "6", "--name", B, *common]) == 0
    return settings.runs_dir


def _merges_file(settings: Settings, value: IntentMerges, name: str = "bitext") -> Path:
    settings.merges_dir.mkdir(parents=True, exist_ok=True)
    path = settings.merges_dir / f"{name}.json"
    path.write_text(value.model_dump_json(indent=2))
    return path


def test_the_sheet_and_an_empty_file_are_written_once(
    settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    assert merges.main(["sheet", "--dataset", "bitext", "--examples", "2"]) == 0
    sheet = (settings.merges_dir / "bitext-sheet.md").read_text()
    for intent in ("SECRET_INTENT_CANCEL", "SECRET_INTENT_REFUND", "SECRET_INTENT_PASSWORD"):
        assert f"## {intent} (SECRET_CATEGORY)" in sheet
    template = settings.merges_dir / "bitext.json"
    assert IntentMerges.model_validate_json(template.read_text()) == IntentMerges(dataset="bitext")
    template.write_text(CANCEL_REFUND.model_dump_json())
    assert merges.main(["sheet", "--dataset", "bitext"]) == 0
    assert IntentMerges.model_validate_json(template.read_text()) == CANCEL_REFUND  # kept
    assert "fill in" in capsys.readouterr().out


def test_check_reports_the_labels_or_why_a_file_is_unusable(
    settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    good = _merges_file(settings, CANCEL_REFUND)
    assert merges.main(["check", str(good)]) == 0
    out = capsys.readouterr().out
    assert "1 groups, 3 intents -> 2 procedure-level labels; annotator tester; blind" in out
    assert "- SECRET_INTENT_CANCEL+SECRET_INTENT_REFUND" in out
    unknown = _merges_file(
        settings, IntentMerges(dataset="bitext", groups=(("SECRET_INTENT_CANCEL", "x"),)), "u"
    )
    assert merges.main(["check", str(unknown)]) == 1
    assert "not usable" in capsys.readouterr().out
    other = _merges_file(settings, IntentMerges(dataset="tickets9000"), "o")
    assert merges.main(["check", str(other)]) == 1
    assert "unknown dataset 'tickets9000'" in capsys.readouterr().out
    unmarked = _merges_file(settings, IntentMerges(dataset="bitext"), "n")
    assert merges.main(["check", str(unmarked)]) == 0
    assert "NOT marked blind" in capsys.readouterr().out


def test_every_evaluation_scores_against_the_merged_intents(runs: Path, settings: Settings) -> None:
    path = _merges_file(settings, CANCEL_REFUND, "procedures")
    assert baseline_sweep.main(["--setup", "emb", "--merges", str(path)]) == 0
    assert llm_baselines.main(["--setup", "emb", "--merges", str(path)]) == 0
    assert reroute.main(["--setup", "emb", "--merges", str(path)]) == 0
    for run in (A, B):
        label_free = RunComparison.model_validate_json(
            (runs / "baselines" / "label-free" / "emb+procedures" / f"{run}.json").read_text()
        )
        assert label_free.score("labelled").units == 2  # one unit per merged intent
        llm = LlmRunComparison.model_validate_json(
            (runs / "baselines" / "llm" / "emb+procedures" / f"{run}.json").read_text()
        )
        partition = llm.score("llm-intent").partition
        assert partition is not None
        assert partition.gold_intents == 2
        coverage = CoverageReport.model_validate_json(
            (runs / "induction" / run / "coverage-emb+procedures.json").read_text()
        )
        assert coverage.intents_total == 2
        assert (runs / "induction" / run / "routing-emb+procedures.json").exists()
    assert (runs / "aggregate" / "baselines-sweep-emb+procedures" / "summary.md").exists()
    assert (runs / "aggregate" / "llm-baselines-sweep-emb+procedures" / "summary.md").exists()
    assert not (runs / "baselines" / "label-free" / "emb").exists()  # kept apart from plain runs


def test_merges_for_another_dataset_are_refused(runs: Path, settings: Settings) -> None:
    banking = IntentMerges(
        dataset="banking77", groups=(("SECRET_INTENT_REFUND", "SECRET_INTENT_CANCEL"),)
    )
    path = _merges_file(settings, banking, "banking77")
    for command in (baseline_sweep.main, llm_baselines.main):
        with pytest.raises(ValueError, match="is a bitext run; the merges are for banking77"):
            command(["--setup", "emb", "--merges", str(path)])
    with pytest.raises(ValueError, match="is a bitext run; the merges are for banking77"):
        reroute.main(["--setup", "emb", "--merges", str(path)])


def test_the_test_split_is_evaluated_apart_and_completely(
    runs: Path, settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    test = registry.load("bitext", settings).splits.test
    path = _merges_file(settings, CANCEL_REFUND, "procedures")
    assert baseline_sweep.main(["--setup", "emb", "--split", "test"]) == 0
    assert llm_baselines.main(["--setup", "emb", "--split", "test"]) == 0
    assert reroute.main(["--setup", "emb", "--split", "test", "--merges", str(path)]) == 0
    assert capsys.readouterr().out.count(TEST_NOTE) == 3
    for run in (A, B):  # B has a dev limit; the test split is always used in full
        label_free = RunComparison.model_validate_json(
            (runs / "baselines" / "label-free" / "emb@test" / f"{run}.json").read_text()
        )
        mcnemar = label_free.score("kmeans").vs_ours_lenient
        assert mcnemar is not None
        scored = mcnemar.both + mcnemar.only_first + mcnemar.only_second + mcnemar.neither
        assert scored == len(test)
        assert (runs / "baselines" / "llm" / "emb@test" / f"{run}.json").exists()
        coverage = CoverageReport.model_validate_json(
            (runs / "induction" / run / "coverage-emb+procedures@test.json").read_text()
        )
        assert (coverage.tickets, coverage.intents_total) == (len(test), 2)
    assert not (runs / "baselines" / "label-free" / "emb").exists()  # dev results untouched
