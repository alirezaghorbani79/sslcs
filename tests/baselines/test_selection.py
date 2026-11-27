import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from sslcs.baselines.orchestration_free.selection import select_dialogues


def _union(sets: list[frozenset[str]]) -> set[str]:
    merged: set[str] = set()
    for item in sets:
        merged |= item
    return merged


def _covers(sets: list[frozenset[str]], chosen: list[int]) -> bool:
    return _union([sets[i] for i in chosen]) == _union(sets)


def test_single_intent_dialogues_pick_one_per_intent() -> None:
    sets = [
        frozenset({"a"}),
        frozenset({"a"}),
        frozenset({"b"}),
        frozenset({"c"}),
        frozenset({"b"}),
    ]
    chosen = select_dialogues(sets, seed=1)
    assert _covers(sets, chosen)
    assert len(chosen) == 3


def test_prefers_dialogues_covering_several_intents() -> None:
    sets = [frozenset({"a", "b", "c"}), frozenset({"a"}), frozenset({"b"}), frozenset({"c"})]
    assert select_dialogues(sets, seed=0) == [0]


def test_costs_change_the_choice() -> None:
    sets = [frozenset({"a", "b"}), frozenset({"a"}), frozenset({"b"})]
    assert select_dialogues(sets, [10.0, 1.0, 1.0], seed=0) == [1, 2]


def test_deterministic_for_a_seed() -> None:
    sets = [frozenset({f"i{k % 5}", f"i{(k * 3) % 7}"}) for k in range(30)]
    assert select_dialogues(sets, seed=4) == select_dialogues(sets, seed=4)


def test_edge_cases() -> None:
    assert select_dialogues([]) == []
    assert select_dialogues([frozenset()]) == []
    with pytest.raises(ValueError, match="one cost per dialogue"):
        select_dialogues([frozenset({"a"})], [1.0, 2.0])
    with pytest.raises(ValueError, match="positive"):
        select_dialogues([frozenset({"a"})], [0.0])


@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.frozensets(st.sampled_from(list("abcdefgh")), min_size=1, max_size=4),
        min_size=1,
        max_size=25,
    ),
    st.integers(min_value=0, max_value=5),
)
def test_always_covers_every_intent(sets: list[frozenset[str]], seed: int) -> None:
    chosen = select_dialogues(sets, seed=seed)
    assert _covers(sets, chosen)
    assert chosen == sorted(set(chosen))
    assert len(chosen) <= len(_union(sets))  # never worse than one dialogue per intent


def test_greedy_completion_covers_what_rounding_missed(monkeypatch: pytest.MonkeyPatch) -> None:
    from sslcs.baselines.orchestration_free import selection  # noqa: PLC0415

    def nothing(weights: list[float], coverage: object) -> list[float]:
        return [0.0] * len(weights)  # rounding then selects nothing

    monkeypatch.setattr(selection, "_solve_lp_relaxation", nothing)
    sets = [frozenset({"a"}), frozenset({"a", "b", "c"}), frozenset({"c"}), frozenset({"b"})]
    assert selection.select_dialogues(sets, seed=0) == [1]  # the best ratio first
    costed = selection.select_dialogues(sets, [1.0, 5.0, 1.0, 1.0], seed=0)
    assert costed == [0, 2, 3]  # cheaper single-intent dialogues win on cost ratio
