import json
from pathlib import Path
from typing import Any

import pytest
import scipy.stats  # pyright: ignore[reportMissingTypeStubs]

from sslcs import aggregate
from sslcs.aggregate import MeanSd, wilcoxon_exact_p


def _scores(cov1: float, strict: float) -> dict[str, Any]:
    return {
        "intents_covered": 27,
        "missing_intents": [],
        "coverage_at": {"1": cov1, "3": cov1 + 0.05},
        "mrr": cov1 + 0.02,
        "per_intent_coverage": {},
    }


def _method(cov1: float, strict: float, units: int, llm: float | None) -> dict[str, Any]:
    return {
        "method": "m",
        "tickets_read": 180,
        "uses_labels": False,
        "units": units,
        "coverage": {
            "tickets": 100,
            "threshold": 0.8,
            "unrouted_rate": 0.1,
            "units": units,
            "intents_total": 27,
            "lenient_share": 0.3,
            "strict": _scores(strict, strict),
            "lenient": _scores(cov1, strict),
            "unit_intents": {},
        },
        "llm_matching": None if llm is None else {"tickets": 30, "umr": 1.0, "coverage_at_1": llm},
    }


def _write(
    runs: Path, seed: int, variant: str, ours: float, of: float, *, llm: float | None
) -> None:
    mcnemar = {"both": 1, "only_first": 2, "only_second": 1, "neither": 0, "p_value": 0.01}
    comparison = {
        "config": {
            "name": "x",
            "ours": "o",
            "oracle": "local",
            "oracle_model": "m",
            "seed": seed,
            "umr_sample": 30,
        },
        "ours": _method(ours, ours - 0.1, 29, llm),
        "orchestration_free": _method(of, of, 27, None if llm is None else llm - 0.2),
        "selected_dialogues": 27,
        "flowchart_nodes": 27,
        "mcnemar_lenient": mcnemar,
        "mcnemar_strict": {**mcnemar, "p_value": 0.2},
        "competitive": ours >= of - 0.02,
    }
    path = runs / "baselines" / "orchestration_free" / f"prelim-seed{seed}-of-{variant}"
    path.mkdir(parents=True)
    (path / "comparison.json").write_text(json.dumps(comparison))


def _induction(runs: Path, seed: int, cost: float) -> None:
    path = runs / "induction" / f"prelim-seed{seed}"
    path.mkdir(parents=True)
    usage = {"calls": 1, "cached_calls": 0, "usage": {"cost_usd": cost}, "cached_usage": {}}
    report: dict[str, Any] = {
        "rounds": [],
        "used_tickets": [],
        "teacher_usage": {"write_skill": usage},
        "library_issues": [],
    }
    (path / "induction.json").write_text(json.dumps(report))


@pytest.mark.parametrize(
    "diffs", [[0.1, 0.2, 0.3], [0.1, -0.2, 0.3], [-0.5, 0.2, -0.1, 0.4, 0.6], [0.3, 0.0, 0.1]]
)
def test_wilcoxon_matches_scipy(diffs: list[float]) -> None:
    nonzero = [d for d in diffs if d != 0]
    outcome: object = scipy.stats.wilcoxon(nonzero, method="exact")  # pyright: ignore[reportUnknownMemberType]
    expected = float(getattr(outcome, "pvalue"))  # noqa: B009
    assert wilcoxon_exact_p(diffs) == pytest.approx(expected)


def test_wilcoxon_limits() -> None:
    assert wilcoxon_exact_p([0.1, 0.2, 0.3]) == 0.25  # the best three seeds can do
    assert wilcoxon_exact_p([0.0, 0.0]) == 1.0


def test_mean_sd() -> None:
    value = MeanSd.of([0.8, 0.9, 1.0])
    assert (value.mean, value.sd) == (0.9, 0.1)
    assert str(value) == "0.900 ± 0.100"
    assert MeanSd.of([0.5]).sd == 0.0
    with pytest.raises(ValueError, match="no values"):
        MeanSd.of([])


def test_aggregate(tmp_path: Path) -> None:
    for seed, (ours, of) in enumerate([(0.90, 0.70), (0.88, 0.72), (0.91, 0.69)]):
        _write(tmp_path, seed, "local", ours, of, llm=0.9)
        _write(tmp_path, seed, "teacher-same", ours, of + 0.2, llm=None)
        _induction(tmp_path, seed, cost=2.0 + seed)
    result = aggregate.aggregate(tmp_path, [0, 1, 2])
    assert result.seeds == (0, 1, 2)
    assert result.ours_skills.mean == 29
    assert result.ours_cost_usd.mean == 3.0
    assert len(result.missing) == 3  # teacher-wdic runs do not exist
    local, same = result.variants
    assert local.variant == "local"
    assert local.ours["cov1_lenient"].mean == pytest.approx(0.8967, abs=1e-4)
    assert local.difference["cov1_lenient"].mean == pytest.approx(0.1933, abs=1e-4)
    assert local.same_sign["cov1_lenient"]
    assert local.wilcoxon_p["cov1_lenient"] == 0.25
    assert local.criterion_met == (True, True, True)
    assert "llm_cov1" in local.ours
    assert "llm_cov1" not in same.ours  # no LLM matching in those runs
    assert not same.same_sign["cov1_lenient"] or same.difference["cov1_lenient"].mean < 0
    text = aggregate.summary(result)
    assert "# Aggregate over seeds 0, 1, 2" in text
    assert "## vs OF as published (Qwen3 oracle)" in text
    assert "| Cov@1 lenient | 0.897 ± 0.015 | 0.703 ± 0.015 | +0.193 ± 0.031 | yes | 0.25 |" in text
    assert "Pre-registered criterion met: 3/3 seeds." in text
    assert "missing runs: 3" in text
    assert "smallest possible two-sided Wilcoxon p-value is 0.25" in text


def test_aggregate_requires_runs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no comparison found"):
        aggregate.aggregate(tmp_path, [0])


def test_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path, 0, "local", 0.9, 0.7, llm=None)
    monkeypatch.setenv("SSLCS_RUNS_DIR", str(tmp_path))
    assert aggregate.main(["--seeds", "0"]) == 0
    assert (tmp_path / "aggregate" / "seeds-0" / "summary.md").exists()
    assert "saved to" in capsys.readouterr().out
