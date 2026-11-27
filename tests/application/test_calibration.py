import numpy as np
import pytest

from sslcs.application.calibration import calibrate_threshold, held_out_top_scores
from sslcs.domain.ids import TicketId
from sslcs.domain.skill import Skill
from tests.fakes import KeywordEmbedder
from tests.helpers import example_data

EMBEDDER = KeywordEmbedder(["refund", "money", "login", "password", "order"])


def _skill(skill_id: str, examples: list[str], evidence: list[str]) -> Skill:
    data = example_data("request_refund" if skill_id == "refund" else "authenticate_customer")
    data["scheduling"]["intent_examples"] = examples
    data["provenance"]["evidence"] = evidence
    return Skill.model_validate(data)


REQUESTS = {
    TicketId("t1"): "refund my money",
    TicketId("t2#r1"): "refund order",
    TicketId("t2#r2"): "login password",
    TicketId("t3"): "password login help",
}
PARENTS = {TicketId("t2#r1"): TicketId("t2"), TicketId("t2#r2"): TicketId("t2")}
SKILLS = [
    _skill("refund", ["money back"], ["t1", "t2#r1"]),
    _skill("auth", ["reset password"], ["t2#r2", "t3"]),
]


def _cos(a: str, b: str) -> float:
    va, vb = EMBEDDER.embed_documents([a, b])
    return float(va @ vb)


def test_a_request_never_matches_its_own_ticket() -> None:
    query = {TicketId("t1"): "refund my money"}
    (score,) = held_out_top_scores(SKILLS, query, {}, EMBEDDER, top_k=1)
    refund, auth = SKILLS
    # t1's own text is left out; the best of every other text of every skill remains
    others = {
        refund.skill_id: ["refund order", "money back", *_profile(refund)],
        auth.skill_id: ["login password", "password login help", "reset password", *_profile(auth)],
    }
    expected = max(_cos("refund my money", t) for texts in others.values() for t in texts)
    assert score == pytest.approx(expected)
    assert score < 0.999  # with its own text it would match itself (cosine 1)


def _profile(skill: Skill) -> list[str]:
    return [f"{skill.name}: {skill.scheduling.goal}"]


def test_split_siblings_are_left_out_together() -> None:
    only = {TicketId("t2#r1"): "refund order"}
    with_sibling_out = held_out_top_scores(SKILLS, only, PARENTS, EMBEDDER, top_k=1)
    no_parents = held_out_top_scores(SKILLS, only, {}, EMBEDDER, top_k=1)
    assert with_sibling_out[0] <= no_parents[0]


def test_threshold_is_the_quantile_of_held_out_scores() -> None:
    calibration = calibrate_threshold(SKILLS, REQUESTS, PARENTS, EMBEDDER, top_k=3)
    scores = sorted(held_out_top_scores(SKILLS, REQUESTS, PARENTS, EMBEDDER, top_k=3))
    assert calibration.requests == 4
    assert calibration.top_scores == tuple(round(s, 4) for s in scores)
    assert calibration.threshold == round(float(np.quantile(scores, 0.05)), 4)
    everything = calibrate_threshold(SKILLS, REQUESTS, PARENTS, EMBEDDER, top_k=3, routed_share=1)
    assert everything.threshold == round(min(scores), 4)


def test_calibration_needs_data_and_a_valid_share() -> None:
    with pytest.raises(ValueError, match="routed_share"):
        calibrate_threshold(SKILLS, REQUESTS, PARENTS, EMBEDDER, top_k=3, routed_share=0)
    with pytest.raises(ValueError, match="no held-out request"):
        calibrate_threshold(SKILLS, {}, {}, EMBEDDER, top_k=3)
    assert held_out_top_scores([], REQUESTS, PARENTS, EMBEDDER, top_k=3) == []
