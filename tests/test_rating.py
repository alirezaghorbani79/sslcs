import csv
import io
import json
import re
from pathlib import Path

import pytest

from sslcs import induce, rating
from sslcs.adapters.datasets import bitext
from sslcs.application.teacher import Teacher
from sslcs.config import Settings
from sslcs.domain.skill import Skill
from sslcs.eval.data import LabeledTicket
from tests.application.induction.world import VOCABULARY, WorldTeacher, labeled_items
from tests.fakes import FunctionTeacherBackend, KeywordEmbedder
from tests.helpers import example_skill

CRITERIA = list(rating.CRITERIA)


def _csv(rows: list[list[str]]) -> str:
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["rater", "item", *CRITERIA, "deploy", "comment"])
    writer.writerows(rows)
    return out.getvalue()


def _skills() -> list[Skill]:
    base = example_skill("request_refund")
    return [base.model_copy(update={"skill_id": f"skill_{i}"}) for i in range(4)]


def test_sampling_is_deterministic_blind_and_keyed() -> None:
    texts: dict[str, str] = {
        str(t): f"text of {t}" for s in _skills() for t in s.provenance.evidence
    }
    runs = {"sweep4b-n100-s0": (_skills(), texts), "sweep4b-n400-s0": (_skills(), texts)}
    items, key = rating.sample_items(runs, per_run=2, seed=3)
    again, same_key = rating.sample_items(runs, per_run=2, seed=3)
    assert items == again
    assert key == same_key
    assert [i.item_id for i in items] == ["S01", "S02", "S03", "S04"]
    assert sorted(e.run for e in key.items.values()) == [
        "sweep4b-n100-s0",
        "sweep4b-n100-s0",
        "sweep4b-n400-s0",
        "sweep4b-n400-s0",
    ]
    for item in items:
        assert "**Origin:**" not in item.markdown
        assert "sweep4b" not in item.markdown
        assert len(item.examples) <= rating.EVIDENCE_SHOWN
    with pytest.raises(ValueError, match="only 4 skills"):
        rating.sample_items(runs, per_run=5, seed=3)


def test_sheet_embeds_items_safely_and_hides_the_key() -> None:
    texts = {"t1": "my order </script><b>x</b>"}
    skill = _skills()[0].model_copy(
        update={"provenance": _skills()[0].provenance.model_copy(update={"evidence": ("t1",)})}
    )
    items, _ = rating.sample_items({"run-n100-s0": ([skill], texts)}, per_run=1, seed=0)
    page = rating.render_sheet(items)
    assert page.count("</script>") == page.count("<script")  # the data cannot close its element
    match = re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S)
    assert match is not None
    data = json.loads(match.group(1).replace("<\\/", "</"))
    assert data["criteria"] == CRITERIA
    assert data["items"][0]["examples"] == ["my order </script><b>x</b>"]
    assert "run-n100-s0" not in page
    for criterion in CRITERIA:
        assert f"<b>{criterion}</b>" in page


def test_parse_skips_unfinished_items_and_rejects_bad_files() -> None:
    text = _csv(
        [
            ["ana", "S01", "5", "4", "4", "3", "5", "yes", "fine"],
            ["ana", "S02", "3", "", "4", "3", "5", "no", ""],  # unfinished
            ["ana", "S03", "2", "2", "3", "1", "4", "", ""],  # deploy not answered
        ]
    )
    parsed = rating.parse_ratings(text)
    assert [(r.item_id, r.deploy) for r in parsed] == [("S01", True), ("S03", None)]
    assert parsed[0].scores["safety"] == 3
    assert parsed[0].comment == "fine"
    with pytest.raises(ValueError, match="unexpected rating columns"):
        rating.parse_ratings("a,b\n1,2\n")


def _key() -> rating.RatingKey:
    return rating.RatingKey(
        seed=0,
        items={
            "S01": rating.KeyEntry(run="sweep4b-n100-s0", skill_id="a", evidence=3),
            "S02": rating.KeyEntry(run="sweep4b-n400-s0", skill_id="b", evidence=9),
            "S03": rating.KeyEntry(run="sweep4b-n400-s0", skill_id="c", evidence=5),
        },
    )


def test_analysis_means_agreement_and_deploy_rate() -> None:
    rows = [
        ["ana", "S01", "5", "5", "5", "5", "5", "yes", ""],
        ["ana", "S02", "3", "3", "3", "3", "3", "no", ""],
        ["ana", "S03", "1", "1", "1", "1", "1", "no", ""],
        ["ben", "S01", "5", "5", "5", "5", "5", "yes", ""],
        ["ben", "S02", "3", "3", "3", "3", "3", "yes", ""],
        ["ben", "S03", "1", "1", "1", "1", "1", "no", ""],
    ]
    analysis = rating.analyse_ratings(rating.parse_ratings(_csv(rows)), _key())
    assert analysis.raters == ("ana", "ben")
    assert analysis.items_rated == 3
    correctness = analysis.criteria[0]
    assert correctness.mean == 3.0
    assert correctness.by_run == {"N=100": 5.0, "N=400": 2.0}
    assert correctness.alpha == 1.0  # identical ratings
    assert correctness.kappa == 1.0
    assert analysis.deploy_rate == 0.5
    assert analysis.deploy_by_run == {"N=100": 1.0, "N=400": 0.25}
    text = rating.summary(analysis)
    assert "| correctness | 3.00 ± 1.79 |" in text
    assert "Deploy after minor edits: 0.500" in text


def test_analysis_with_one_rater_or_bad_items() -> None:
    one = rating.parse_ratings(_csv([["ana", "S01", "4", "4", "4", "4", "4", "yes", ""]]))
    analysis = rating.analyse_ratings(one, _key())
    assert analysis.criteria[0].alpha is None
    assert analysis.criteria[0].kappa is None
    assert analysis.criteria[0].sd == 0.0
    constant = rating.parse_ratings(
        _csv(
            [
                ["ana", "S01", "4", "4", "4", "4", "4", "yes", ""],
                ["ben", "S01", "4", "4", "4", "4", "4", "", ""],
            ]
        )
    )
    flat = rating.analyse_ratings(constant, _key())
    assert (flat.criteria[0].alpha, flat.criteria[0].kappa) == (None, None)  # no variation
    stray = rating.parse_ratings(_csv([["ana", "S99", "4", "4", "4", "4", "4", "yes", ""]]))
    with pytest.raises(ValueError, match="not in the key"):
        rating.analyse_ratings(stray, _key())
    with pytest.raises(ValueError, match="no completed ratings"):
        rating.analyse_ratings([], _key())


def test_run_group_falls_back_to_the_run_name() -> None:
    assert rating._run_group("sweep4b-n100-s2") == "N=100"  # pyright: ignore[reportPrivateUsage]
    assert rating._run_group("prelim") == "prelim"  # pyright: ignore[reportPrivateUsage]


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    def fake_load(directory: Path) -> list[LabeledTicket]:
        return labeled_items()

    def fake_teacher(settings: Settings) -> Teacher:
        return Teacher(FunctionTeacherBackend(WorldTeacher()))

    def fake_embedder(settings: Settings) -> KeywordEmbedder:
        return KeywordEmbedder(VOCABULARY)

    monkeypatch.setattr(bitext, "load", fake_load)
    monkeypatch.setattr(induce, "build_teacher", fake_teacher)
    monkeypatch.setattr(induce, "build_embedder", fake_embedder)
    for name in ("RUNS_DIR", "SPLITS_DIR", "DATA_DIR"):
        monkeypatch.setenv(f"SSLCS_{name}", str(tmp_path / name.lower()))
    common = ["--gap-rounds", "0", "--threshold", "0.8"]
    assert induce.main(["--n", "12", "--seed", "1", "--name", "sweep-n12-s1", *common]) == 0
    assert induce.main(["--n", "15", "--seed", "2", "--name", "sweep-n15-s2", *common]) == 0
    return tmp_path


def test_make_and_analyse_end_to_end(runs: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = runs / "rating"
    args = ["make", "--runs", "sweep-n12-s1", "sweep-n15-s2", "--per-run", "1", "--out", str(out)]
    assert rating.main(args) == 0
    page = (out / "rating-sheet.html").read_text()
    key = rating.RatingKey.model_validate_json((out / "key.json").read_text())
    assert set(key.items) == {"S01", "S02"}
    assert "sweep-n12" not in page
    rows = [["ana", item, "4", "4", "3", "5", "4", "yes", ""] for item in key.items]
    (out / "ratings-ana.csv").write_text(_csv(rows))
    capsys.readouterr()
    assert (
        rating.main(["analyse", str(out / "ratings-ana.csv"), "--key", str(out / "key.json")]) == 0
    )
    assert "| correctness | 4.00 ± 0.00 |" in capsys.readouterr().out
    assert (out / "summary.md").exists()
    assert rating.RatingAnalysis.model_validate_json(
        (out / "analysis.json").read_text()
    ).raters == ("ana",)
