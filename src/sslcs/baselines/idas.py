"""IDAS-style baseline (De Raedt et al., NLP4ConvAI 2023): LLM labels, then clustering.

Uses the same teacher and embedder as the induced library:

1. *Prototypes*: the ticket closest to each k-means centroid.
2. *Labels*: the teacher labels each prototype in at most five words, then every other ticket in
   context, with the ``DEMONSTRATIONS`` most similar labelled tickets as examples (seeded order).
3. *Representation*: mean of ticket and label embedding, smoothed over the n' nearest neighbours;
   n' maximises the silhouette of step 4.
4. *Clustering*: spherical k-means with k = the number of skills of the compared run.

Deviation from IDAS: ``BATCH`` tickets are labelled per call instead of one, each with its own
nearest examples. A label still too long after repairs is cut to five words.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Annotated, Final

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, ValidationError

from sslcs.application.induction.prompts import TICKET_NOTE
from sslcs.application.repair import RepairFailedError, generate_with_repair
from sslcs.application.teacher import Teacher
from sslcs.baselines.clustering import Labels, silhouette, spherical_kmeans
from sslcs.domain.base import Frozen
from sslcs.domain.ids import NON_EMPTY
from sslcs.domain.ticket import Ticket
from sslcs.ports.embedder import Embedder, Vectors
from sslcs.ports.llm import TeacherRequest

BATCH: Final = 20
"""Tickets labelled per teacher call (IDAS: one)."""
DEMONSTRATIONS: Final = 8
"""In-context examples per ticket (IDAS's n = 8)."""
MAX_LABEL_WORDS: Final = 5
SMOOTHING: Final = tuple(range(1, 11))
"""Candidate n' for neighbour smoothing (1 = none)."""

SYSTEM: Final = f"""\
You label the messages customers send to a company with their intent. {TICKET_NOTE}

A label describes what the customer wants in at most {MAX_LABEL_WORDS} words. Messages with the \
same intent get the same label."""

type MessageNumber = Annotated[int, Field(ge=1)]


class MessageLabel(Frozen):
    message: MessageNumber
    label: Annotated[str, NON_EMPTY]


class MessageLabels(Frozen):
    labels: tuple[MessageLabel, ...]


@dataclass(frozen=True, slots=True)
class IdasLabels:
    """One label per ticket (in the order of the tickets) and the prototype indices."""

    labels: tuple[str, ...]
    prototypes: tuple[int, ...]


def check_labels(answer: MessageLabels, n_messages: int) -> list[str]:
    numbers = [item.message for item in answer.labels]
    counts = Counter(numbers)
    problems = [
        f"message {n} is labelled {c} times; label every message exactly once"
        for n, c in sorted(counts.items())
        if c > 1
    ]
    problems += [
        f"message number {n} does not exist (there are {n_messages} messages)"
        for n in sorted({n for n in numbers if n > n_messages})
    ]
    problems += [f"message {n} has no label" for n in range(1, n_messages + 1) if n not in counts]
    problems += [
        f"the label of message {item.message} has more than {MAX_LABEL_WORDS} words: {item.label!r}"
        for item in answer.labels
        if len(item.label.split()) > MAX_LABEL_WORDS
    ]
    return problems


def prototype_prompt(texts: Sequence[str]) -> str:
    lines = [f"{i}. {text}" for i, text in enumerate(texts, start=1)]
    return "\n".join(
        [
            f"## Messages ({len(texts)})",
            *lines,
            "",
            f"Describe the request of every message in at most {MAX_LABEL_WORDS} words.",
        ]
    )


def batch_prompt(examples: Sequence[tuple[str, str]], texts: Sequence[str]) -> str:
    """``examples``: (message, label) pairs already labelled."""
    shown = [f"- {text} => {label}" for text, label in examples]
    lines = [f"{i}. {text}" for i, text in enumerate(texts, start=1)]
    return "\n".join(
        [
            "## Labelled examples",
            *shown,
            "",
            f"## Messages ({len(texts)})",
            *lines,
            "",
            "Label every message. If it has the same intent as an example, use that example's "
            f"label exactly; otherwise write a new label of at most {MAX_LABEL_WORDS} words.",
        ]
    )


def shortened(answer: MessageLabels) -> MessageLabels:
    """The answer with every label cut to its first ``MAX_LABEL_WORDS`` words."""
    return MessageLabels(
        labels=tuple(
            item.model_copy(update={"label": " ".join(item.label.split()[:MAX_LABEL_WORDS])})
            for item in answer.labels
        )
    )


def _ask(teacher: Teacher, task: str, prompt: str, n: int, max_repairs: int) -> list[str]:
    """Labels for messages 1..n. If only label length is still wrong after the repairs, labels are
    cut to ``MAX_LABEL_WORDS`` words; any other remaining problem is an error."""
    request = TeacherRequest(task=task, system=SYSTEM, prompt=prompt)
    try:
        answer = generate_with_repair(
            teacher,
            request,
            MessageLabels,
            check=lambda a: check_labels(a, n),
            max_repairs=max_repairs,
        ).value
    except RepairFailedError as exc:
        if not exc.attempts:
            raise
        try:
            last = shortened(MessageLabels.model_validate(exc.attempts[-1].output))
        except ValidationError:
            raise exc from None
        if check_labels(last, n):
            raise
        answer = last
    by_number = {item.message: item.label.strip() for item in answer.labels}
    return [by_number[i] for i in range(1, n + 1)]


def _normalise(vectors: NDArray[np.floating]) -> Vectors:
    as32 = vectors.astype(np.float32)
    norms = np.linalg.norm(as32, axis=1, keepdims=True)
    return (as32 / np.where(norms == 0, 1.0, norms)).astype(np.float32)


def prototypes(vectors: Vectors, k: int, *, seed: int) -> list[int]:
    """Index of the ticket closest to each k-means centroid (one per cluster)."""
    clusters = spherical_kmeans(vectors, k, seed=seed)
    points = _normalise(vectors)
    chosen: list[int] = []
    for cluster in range(int(clusters.max()) + 1):
        members = np.flatnonzero(clusters == cluster)
        centre = points[members].mean(axis=0)
        chosen.append(int(members[int(np.argmax(points[members] @ centre))]))
    return chosen


def label_tickets(
    teacher: Teacher,
    embedder: Embedder,
    tickets: Sequence[Ticket],
    k: int,
    *,
    seed: int,
    batch: int = BATCH,
    max_repairs: int = 3,
) -> IdasLabels:
    """Steps 1 and 2: prototypes, their labels, then every other ticket labelled in context."""
    texts = [t.text for t in tickets]
    vectors = _normalise(embedder.embed_documents(texts))
    protos = prototypes(vectors, k, seed=seed)
    labels: dict[int, str] = dict(
        zip(
            protos,
            _ask(
                teacher,
                "idas_prototypes",
                prototype_prompt([texts[i] for i in protos]),
                len(protos),
                max_repairs,
            ),
            strict=True,
        )
    )
    order: list[int] = np.random.default_rng(seed).permutation(len(texts)).tolist()
    rest = [i for i in order if i not in labels]
    for start in range(0, len(rest), batch):
        chunk = rest[start : start + batch]
        known = list(labels)
        examples: dict[int, None] = {}
        for i in chunk:
            similarity = vectors[known] @ vectors[i]
            nearest: list[int] = np.argsort(-similarity, kind="stable")[:DEMONSTRATIONS].tolist()
            for j in nearest:
                examples.setdefault(known[j])
        answer = _ask(
            teacher,
            "idas_labels",
            batch_prompt([(texts[j], labels[j]) for j in examples], [texts[i] for i in chunk]),
            len(chunk),
            max_repairs,
        )
        labels.update(zip(chunk, answer, strict=True))
    return IdasLabels(labels=tuple(labels[i] for i in range(len(texts))), prototypes=tuple(protos))


def representation(
    embedder: Embedder, tickets: Sequence[Ticket], labels: Sequence[str], neighbours: int
) -> Vectors:
    """Step 3: mean of ticket and label embedding, averaged over the ``neighbours`` most similar
    tickets (the ticket itself included)."""
    if len(labels) != len(tickets):
        raise ValueError("one label per ticket required")
    if neighbours < 1:
        raise ValueError("neighbours must be at least 1")
    combined = _normalise(
        embedder.embed_documents([t.text for t in tickets]) + embedder.embed_documents(list(labels))
    )
    if neighbours == 1:
        return combined
    similarity = combined @ combined.T
    nearest = np.argsort(-similarity, axis=1, kind="stable")[:, :neighbours]
    return _normalise(combined[nearest].mean(axis=1))


def cluster(
    embedder: Embedder,
    tickets: Sequence[Ticket],
    labels: Sequence[str],
    k: int,
    *,
    seed: int,
    smoothing: Sequence[int] = SMOOTHING,
) -> tuple[int, Labels]:
    """Steps 3 and 4: the n' whose k-means partition has the best silhouette (smallest on ties),
    and that partition."""
    best: tuple[float, int, Labels] | None = None
    for neighbours in sorted({n for n in smoothing if 1 <= n <= len(tickets)}):
        vectors = representation(embedder, tickets, labels, neighbours)
        partition = spherical_kmeans(vectors, k, seed=seed)
        score = silhouette(vectors, partition)
        if best is None or score > best[0] + 1e-12:
            best = (score, neighbours, partition)
    if best is None:
        raise ValueError("no smoothing candidate between 1 and the number of tickets")
    return best[1], best[2]
