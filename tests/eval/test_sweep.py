import pytest

from sslcs import sweep_analysis
from sslcs.application.routing import RouterConfig
from sslcs.domain.ids import TicketId
from sslcs.domain.ticket import Ticket
from sslcs.eval.data import LabeledTicket
from sslcs.eval.sweep import (
    RunPoint,
    SampleReference,
    achievable_ceiling,
    intents_in,
    sample_of,
    sample_reference,
    supervised_library,
)
from sslcs.routing_setups import V1, V2
from tests.fakes import KeywordEmbedder


def _item(n: int, text: str, intent: str) -> LabeledTicket:
    return LabeledTicket(ticket=Ticket(ticket_id=TicketId(f"t{n}"), text=text), intent=intent)


SAMPLE = [
    _item(1, "refund my money", "refund"),
    _item(2, "refund please", "refund"),
    _item(3, "cancel order", "cancel"),
]
DEV = [
    _item(10, "money refund", "refund"),
    _item(11, "cancel it", "cancel"),
    _item(12, "reset password", "password"),
    _item(13, "refund now", "refund"),
]
EMBEDDER = KeywordEmbedder(["refund", "money", "cancel", "order", "password"])


def test_intents_and_achievable_ceiling() -> None:
    assert intents_in(SAMPLE) == {"refund", "cancel"}
    assert achievable_ceiling({"refund", "cancel"}, DEV) == 0.75
    with pytest.raises(ValueError, match="no evaluation tickets"):
        achievable_ceiling(set(), [])


def test_supervised_library_groups_by_gold_intent() -> None:
    units, mapping = supervised_library(SAMPLE)
    assert [(u.unit_id, u.texts) for u in units] == [
        ("cancel", ("cancel order",)),
        ("refund", ("refund my money", "refund please")),
    ]
    assert mapping["refund"].intents == ("refund",)
    assert mapping["refund"].evidence == 2


def test_sample_reference() -> None:
    reference = sample_reference(SAMPLE, DEV, EMBEDDER)
    assert reference.intents_in_sample == 2
    assert reference.achievable_ceiling == 0.75
    assert reference.supervised_coverage_at_1 == 0.75  # password cannot be covered


def test_sample_of() -> None:
    labelled = {i.ticket.ticket_id: i for i in SAMPLE}
    assert sample_of([TicketId("t3"), TicketId("t1")], labelled) == [SAMPLE[2], SAMPLE[0]]


def _point(
    n: int, seed: int, *, found: int, present: int, cov: float, ceiling: float, total: int = 27
) -> RunPoint:
    return RunPoint(
        name=f"sweep-n{n}-s{seed}",
        n=n,
        seed=seed,
        skills=found,
        intents_found=found,
        intents_total=total,
        coverage_lenient=cov,
        coverage_strict=cov - 0.05,
        mrr_lenient=cov + 0.03,
        reference=SampleReference(
            intents_in_sample=present,
            achievable_ceiling=ceiling,
            supervised_coverage_at_1=ceiling - 0.02,
        ),
    )


def test_run_point_ratios() -> None:
    point = _point(25, 0, found=16, present=17, cov=0.52, ceiling=0.63)
    assert point.found_share == pytest.approx(16 / 17)
    assert point.efficiency == pytest.approx(0.52 / 0.63)
    assert point.supervised_ratio == pytest.approx(0.52 / 0.61)


def test_analysis_criteria() -> None:
    points = (
        [_point(25, s, found=17, present=17, cov=0.55 + s * 0.01, ceiling=0.63) for s in range(3)]
        + [
            _point(100, s, found=27, present=27, cov=0.88 + s * 0.005, ceiling=1.0)
            for s in range(3)
        ]
        + [_point(400, s, found=27, present=27, cov=0.84, ceiling=1.0) for s in range(2)]
    )
    analysis = sweep_analysis.analyse(points)
    small, mid, large = analysis.sizes
    assert (small.n, mid.n, large.n) == (25, 100, 400)
    assert small.c1
    assert small.c2
    assert small.c4
    assert small.c3 is None  # below the plateau size
    assert mid.c3 is True
    assert large.c3 is False  # 0.84 < 0.85
    assert large.c2 is False  # 0.84 / 1.0 < 0.85
    assert analysis.passed == {
        "C1 found": True,
        "C2 efficiency": False,
        "C3 plateau": False,
        "C4 stability": True,
    }
    text = sweep_analysis.summary(analysis)
    assert text.startswith("# Experiment 1: coverage vs. tickets read")
    assert "| 400 | 2 |" in text
    assert "C3 plateau FAIL" in text
    assert "| n/a |" in text


def test_plateau_needs_every_intent_of_the_dataset() -> None:
    """C3 compares with the dataset's own intent count (27 for Bitext, 77 for BANKING77)."""
    full = [_point(100, s, found=77, present=77, cov=0.9, ceiling=1.0, total=77) for s in range(3)]
    short = [_point(100, s, found=76, present=77, cov=0.9, ceiling=1.0, total=77) for s in range(3)]
    assert sweep_analysis.analyse(full).sizes[0].c3 is True
    assert sweep_analysis.analyse(short).sizes[0].c3 is False


def test_unstable_seeds_fail_c4() -> None:
    points = [
        _point(50, s, found=23, present=23, cov=cov, ceiling=0.9)
        for s, cov in enumerate([0.70, 0.78, 0.86])
    ]
    assert sweep_analysis.analyse(points).sizes[0].c4 is False


def test_sample_reference_uses_the_setups_matching() -> None:
    sample = [
        _item(1, "refund", "refund"),
        _item(2, "money money money money", "refund"),
        _item(3, "refund cancel", "cancel"),
    ]
    dev = [_item(10, "refund", "refund")]
    best_match = sample_reference(sample, dev, EMBEDDER)
    mean_of_two = sample_reference(sample, dev, EMBEDDER, RouterConfig(top_k=2))
    # best match: "refund" is identical to a refund text; mean of two: the refund unit's second
    # text ("money ...") drags it below the single cancel text "refund cancel"
    assert best_match.supervised_coverage_at_1 == 1.0
    assert mean_of_two.supervised_coverage_at_1 == 0.0


def test_coverage_file_per_setup() -> None:
    assert sweep_analysis.coverage_file(V1) == "coverage.json"
    assert sweep_analysis.coverage_file(V2) == "coverage-v2.json"


def test_summary_names_the_setup() -> None:
    points = [_point(50, 0, found=23, present=23, cov=0.8, ceiling=0.9)]
    assert sweep_analysis.analyse(points).setup == "v1"
    text = sweep_analysis.summary(sweep_analysis.analyse(points, "v2"))
    assert "Runs: `sweep-*` · routing setup: `v2`" in text
    text = sweep_analysis.summary(sweep_analysis.analyse(points, "v2", "sweep4b"))
    assert "Runs: `sweep4b-*` · routing setup: `v2`" in text


def test_run_names_per_family() -> None:
    plain = sweep_analysis.run_name("sweep")
    assert plain.match("sweep-n100-s2")
    assert not plain.match("sweep4b-n100-s2")  # families never mix
    discovery = sweep_analysis.run_name("sweep4b")
    match = discovery.match("sweep4b-n25-s0")
    assert match is not None
    assert match.groups() == ("25", "0")
    assert not discovery.match("sweep-n25-s0")
    abcd = sweep_analysis.run_name("abcd-tickets")  # hyphens join the parts of a family name
    assert abcd.match("abcd-tickets-n200-s1")
    assert not abcd.match("abcd-guided-n200-s1")
    assert not sweep_analysis.run_name("abcd").match("abcd-tickets-n200-s1")
    for bad in ("", "Sweep", "a--b", "-a", "a-", "x.*"):
        with pytest.raises(ValueError, match="invalid run prefix"):
            sweep_analysis.run_name(bad)
