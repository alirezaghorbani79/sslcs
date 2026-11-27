"""Label-free baselines, evaluated on exactly the tickets an induction run read.

Every method is routed over the same dev tickets and scored by the same coverage code, with the
unit-to-intent mapping going through evidence tickets. Methods:

* ``ours``: the induced library;
* ``ours-evidence``: the induced grouping, each skill reduced to its evidence tickets;
* ``kmeans`` / ``agglomerative``: spherical k-means / average linkage, k = number of skills;
* ``kmeans-auto``: spherical k-means with k chosen by silhouette;
* ``ours-bm25`` / ``kmeans-bm25``: the induced library / ``kmeans`` clusters routed by BM25;
* ``labelled``: one unit per gold intent of the sample (uses labels);
* ``singleton``: every ticket its own unit (a labelled 1-NN classifier; diagnostic).

Methods that group the sample also get partition scores (``sslcs.eval.partition``).
"""

from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np

from sslcs.application.lexical import LexicalRouter
from sslcs.application.routing import Router, RouterConfig, RoutingUnit, TicketRouter, skill_unit
from sslcs.baselines.clustering import (
    Labels,
    average_linkage,
    choose_k,
    cluster_units,
    spherical_kmeans,
)
from sslcs.domain.base import Frozen
from sslcs.domain.ids import TicketId
from sslcs.domain.library import SkillLibrary
from sslcs.eval.coverage import (
    CoverageReport,
    UnitIntent,
    evaluate_coverage,
    map_skill_intents,
    map_unit_intents,
)
from sslcs.eval.data import LabeledTicket, gold_intents, tickets
from sslcs.eval.paired import McNemar, mcnemar, top1_hits
from sslcs.eval.partition import PartitionScores, score_partition
from sslcs.eval.sweep import supervised_library
from sslcs.ports.embedder import Embedder

OURS: Final = "ours"
METHODS: Final = (
    OURS,
    "ours-evidence",
    "kmeans",
    "agglomerative",
    "kmeans-auto",
    "kmeans-bm25",
    "ours-bm25",
    "labelled",
    "singleton",
)
USES_LABELS: Final = frozenset({"labelled", "singleton"})
ABLATIONS: Final = frozenset({"ours-evidence", "ours-bm25"})
"""Variants of the induced library (not baselines)."""
BASELINES: Final = tuple(m for m in METHODS if m != OURS and m not in USES_LABELS | ABLATIONS)
"""The label-free baselines."""
MAX_AUTO_K: Final = 80
"""Largest k tried by ``kmeans-auto`` (also bounded by n - 1)."""


class MethodScore(Frozen):
    method: str
    units: int
    uses_labels: bool
    lenient_at_1: float
    strict_at_1: float
    lenient_at_3: float
    mrr_lenient: float
    intents_covered: int
    """Intents covered under the lenient mapping."""
    vs_ours_lenient: McNemar | None = None
    vs_ours_strict: McNemar | None = None
    partition: PartitionScores | None = None
    """How the method's grouping of the sample agrees with the gold intents (``None`` for the
    labelled reference, whose grouping is the gold one, and in results saved before it existed)."""


class RunComparison(Frozen):
    run: str
    n: int
    seed: int
    skills: int
    auto_k: int
    methods: tuple[MethodScore, ...]

    def score(self, method: str) -> MethodScore:
        return next(m for m in self.methods if m.method == method)


def evidence_units(
    library: SkillLibrary, texts: Mapping[TicketId, str], max_texts: int
) -> list[RoutingUnit]:
    """The library's skills with the teacher's texts removed: each is only its evidence tickets."""
    units: list[RoutingUnit] = []
    for skill in library.active():
        evidence = [texts[t] for t in skill.provenance.evidence if t in texts][:max_texts]
        units.append(RoutingUnit(unit_id=skill.skill_id, texts=tuple(dict.fromkeys(evidence))))
    return units


def auto_candidates(n: int) -> list[int]:
    """The k tried when k is chosen by silhouette for a sample of ``n`` tickets."""
    return list(range(2, min(n - 1, MAX_AUTO_K) + 1))


def compare_run(
    *,
    run: str,
    n: int,
    seed: int,
    library: SkillLibrary,
    sample: Sequence[LabeledTicket],
    dev: Sequence[LabeledTicket],
    embedder: Embedder,
    config: RouterConfig,
    all_intents: Sequence[str],
) -> RunComparison:
    """Score every method of this module for one run (see the module docstring)."""
    sample_tickets = tickets(sample)
    texts = {t.ticket_id: t.text for t in sample_tickets}
    sample_gold = gold_intents(sample)
    skills = len(library.active())
    vectors = embedder.embed_documents([t.text for t in sample_tickets])

    skill_units = [skill_unit(s, texts, config.max_exemplars) for s in library.active()]
    skill_mapping = map_skill_intents(library, sample_gold)
    skill_evidence: dict[str, Sequence[TicketId]] = {
        s.skill_id: s.provenance.evidence for s in library.active()
    }
    groupings: dict[str, Mapping[str, Sequence[TicketId]]] = {
        OURS: skill_evidence,
        "ours-evidence": skill_evidence,
        "ours-bm25": skill_evidence,
    }
    plan: dict[str, tuple[TicketRouter, Mapping[str, UnitIntent]]] = {
        OURS: (Router(skill_units, embedder, config), skill_mapping),
        "ours-evidence": (
            Router(
                evidence_units(library, texts, config.max_exemplars or len(sample)),
                embedder,
                config,
            ),
            skill_mapping,
        ),
        "ours-bm25": (LexicalRouter(skill_units), skill_mapping),
    }

    def clustered(name: str, labels: Labels) -> None:
        units, evidence = cluster_units(sample_tickets, labels, prefix=f"{name}-")
        plan[name] = (Router(units, embedder, config), map_unit_intents(evidence, sample_gold))
        groupings[name] = evidence

    k = min(skills, len(sample)) if skills else 1
    kmeans_labels = spherical_kmeans(vectors, k, seed=seed)
    clustered("kmeans", kmeans_labels)
    kmeans_units, kmeans_evidence = cluster_units(sample_tickets, kmeans_labels, prefix="kmeans-")
    plan["kmeans-bm25"] = (
        LexicalRouter(kmeans_units),
        map_unit_intents(kmeans_evidence, sample_gold),
    )
    groupings["kmeans-bm25"] = kmeans_evidence
    clustered("agglomerative", average_linkage(vectors, k))
    auto_k, auto_labels = choose_k(vectors, auto_candidates(len(sample)), seed=seed)
    clustered("kmeans-auto", auto_labels)
    clustered("singleton", np.arange(len(sample), dtype=np.int64))
    labelled_units, labelled_mapping = supervised_library(sample)
    plan["labelled"] = (Router(labelled_units, embedder, config), labelled_mapping)

    scores = score_methods(
        METHODS, plan, groupings, sample=sample, dev=dev, all_intents=all_intents
    )
    return RunComparison(run=run, n=n, seed=seed, skills=skills, auto_k=auto_k, methods=scores)


type Plan = Mapping[str, tuple[TicketRouter, Mapping[str, UnitIntent]]]
"""Method -> its router and the gold intents each of its units stands for."""


def score_methods(
    methods: Sequence[str],
    plan: Plan,
    groupings: Mapping[str, Mapping[str, Sequence[TicketId]]],
    *,
    sample: Sequence[LabeledTicket],
    dev: Sequence[LabeledTicket],
    all_intents: Sequence[str],
) -> tuple[MethodScore, ...]:
    """Route ``dev`` with every method and score coverage, a paired McNemar test against ``ours``
    (which must be among ``methods``), and partition scores where ``groupings`` has one."""
    if OURS not in methods:
        raise ValueError(f"{OURS!r} must be among the methods (the paired tests compare with it)")
    dev_gold = gold_intents(dev)
    dev_tickets = tickets(dev)
    reports: dict[str, CoverageReport] = {}
    hits: dict[str, tuple[dict[TicketId, bool], dict[TicketId, bool]]] = {}
    for method in methods:
        router, mapping = plan[method]
        routes = router.route(dev_tickets)
        reports[method] = evaluate_coverage(
            routes, dev_gold, mapping, threshold=0.0, all_intents=all_intents
        )
        hits[method] = (
            top1_hits(routes, dev_gold, mapping, lenient=True),
            top1_hits(routes, dev_gold, mapping, lenient=False),
        )
    sample_gold = gold_intents(sample)
    sample_ids = [item.ticket.ticket_id for item in sample]
    scores: list[MethodScore] = []
    for method in methods:
        report = reports[method]
        paired = method != OURS
        grouping = groupings.get(method)
        scores.append(
            MethodScore(
                method=method,
                units=report.units,
                uses_labels=method in USES_LABELS,
                lenient_at_1=report.lenient.coverage_at[1],
                strict_at_1=report.strict.coverage_at[1],
                lenient_at_3=report.lenient.coverage_at[3],
                mrr_lenient=report.lenient.mrr,
                intents_covered=report.lenient.intents_covered,
                vs_ours_lenient=mcnemar(hits[OURS][0], hits[method][0]) if paired else None,
                vs_ours_strict=mcnemar(hits[OURS][1], hits[method][1]) if paired else None,
                partition=(
                    None if grouping is None else score_partition(grouping, sample_gold, sample_ids)
                ),
            )
        )
    return tuple(scores)
