import math

import numpy as np
import pytest
from pydantic import JsonValue

from sslcs.application.repair import RepairFailedError
from sslcs.application.teacher import Teacher
from sslcs.baselines.idas import (  # pyright: ignore[reportPrivateUsage]
    DEMONSTRATIONS,
    MAX_LABEL_WORDS,
    MessageLabel,
    MessageLabels,
    _ask,  # pyright: ignore[reportPrivateUsage]
    batch_prompt,
    check_labels,
    cluster,
    label_tickets,
    prototypes,
    representation,
)
from sslcs.domain.ticket import Ticket
from tests.application.induction.world import VOCABULARY, WorldTeacher, skill_for, ticket
from tests.fakes import FakeTeacherBackend, FunctionTeacherBackend, KeywordEmbedder

ACTIONS = ["cancel my order", "where is my refund", "reset my password"]
TICKETS: list[Ticket] = [ticket(i, f"{ACTIONS[i % 3]} please #{i}") for i in range(1, 31)]
TRUTH = [i % 3 for i in range(1, 31)]


def _same_partition(a: list[int], b: list[int]) -> bool:
    return len(set(zip(a, b, strict=True))) == len(set(a)) == len(set(b))


def test_check_labels_lists_every_problem() -> None:
    answer = MessageLabels(
        labels=(
            MessageLabel(message=1, label="cancel order"),
            MessageLabel(message=1, label="cancel order"),
            MessageLabel(message=4, label="one two three four five six"),
        )
    )
    assert check_labels(answer, 3) == [
        "message 1 is labelled 2 times; label every message exactly once",
        "message number 4 does not exist (there are 3 messages)",
        "message 2 has no label",
        "message 3 has no label",
        f"the label of message 4 has more than {MAX_LABEL_WORDS} words: "
        "'one two three four five six'",
    ]


def test_prototypes_are_the_tickets_closest_to_each_centroid() -> None:
    vectors = np.array(
        [[1, 0], [0.9, 0.1], [0.8, 0.2], [0, 1], [0.1, 0.9], [0.2, 0.8]], dtype=np.float32
    )
    chosen = prototypes(vectors, 2, seed=0)
    assert sorted(chosen) == [1, 4]  # the middle member of each blob


def test_labels_come_from_prototypes_then_batches_with_nearest_examples() -> None:
    backend = FunctionTeacherBackend(WorldTeacher())
    result = label_tickets(
        Teacher(backend), KeywordEmbedder(VOCABULARY), TICKETS, 3, seed=1, batch=10
    )
    assert len(result.labels) == len(TICKETS)
    assert len(result.prototypes) == 3
    assert {result.labels[i] for i in result.prototypes} == {
        "cancel order",
        "track refund",
        "reset password",
    }
    for text, label in zip((t.text for t in TICKETS), result.labels, strict=True):
        assert label == (skill_for(text) or "other_request").replace("_", " ")
    tasks = backend.tasks()
    assert tasks == ["idas_prototypes"] + ["idas_labels"] * math.ceil(27 / 10)
    first_batch = backend.requests[1].prompt
    examples = first_batch.split("## Labelled examples\n", 1)[1].split("\n\n", 1)[0].splitlines()
    assert 1 <= len(examples) <= DEMONSTRATIONS * 10
    assert all(" => " in line for line in examples)  # (message, label) demonstrations
    for request in backend.requests:
        assert "SECRET" not in request.prompt + request.system


def test_batch_prompt_shows_examples_then_messages() -> None:
    prompt = batch_prompt([("cancel it", "cancel order")], ["refund?"])
    assert prompt.splitlines()[:5] == [
        "## Labelled examples",
        "- cancel it => cancel order",
        "",
        "## Messages (1)",
        "1. refund?",
    ]


def test_representation_averages_ticket_and_label_then_smooths() -> None:
    embedder = KeywordEmbedder(VOCABULARY)
    labels = ["cancel order"] * len(TICKETS)
    single = representation(embedder, TICKETS, labels, 1)
    assert single.shape == (len(TICKETS), embedder.dimension)
    assert np.allclose(np.linalg.norm(single, axis=1), 1.0, atol=1e-5)
    smoothed = representation(embedder, TICKETS, labels, 5)
    assert np.allclose(np.linalg.norm(smoothed, axis=1), 1.0, atol=1e-5)
    with pytest.raises(ValueError, match="one label per ticket"):
        representation(embedder, TICKETS, labels[:-1], 1)
    with pytest.raises(ValueError, match="at least 1"):
        representation(embedder, TICKETS, labels, 0)


def test_cluster_recovers_the_intents_and_reports_the_smoothing() -> None:
    embedder = KeywordEmbedder(VOCABULARY)
    labels = [ACTIONS[i % 3] for i in range(1, 31)]
    neighbours, partition = cluster(embedder, TICKETS, labels, 3, seed=0, smoothing=(1, 3, 99))
    assert neighbours in (1, 3)  # 99 exceeds the number of tickets and is skipped
    assert _same_partition(partition.tolist(), TRUTH)
    with pytest.raises(ValueError, match="no smoothing candidate"):
        cluster(embedder, TICKETS, labels, 3, seed=0, smoothing=(0,))


def test_labels_still_too_long_after_repairs_are_cut_to_five_words() -> None:
    long: JsonValue = {"labels": [{"message": 1, "label": "ask if friends can send money"}]}
    teacher = Teacher(FakeTeacherBackend([long, long]))
    assert _ask(teacher, "idas_labels", "p", 1, max_repairs=1) == ["ask if friends can send"]
    missing: JsonValue = {"labels": []}
    with pytest.raises(RepairFailedError):  # other problems are not papered over
        _ask(Teacher(FakeTeacherBackend([missing, missing])), "idas_labels", "p", 1, max_repairs=1)
    broken: JsonValue = {"labels": "none"}
    with pytest.raises(RepairFailedError):  # nor an answer that is not even labels
        _ask(Teacher(FakeTeacherBackend([broken, broken])), "idas_labels", "p", 1, max_repairs=1)
    with pytest.raises(RepairFailedError):
        _ask(Teacher(FakeTeacherBackend([])), "idas_labels", "p", 1, max_repairs=-1)
