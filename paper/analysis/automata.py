"""Models of a log read as automata over actions, with their scores: *complete*, *exact*, and
*precision*, the escaping-edges measure of process mining (see ``process_discovery.py``)."""

from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable, Sequence

END = "<end>"
type Path = tuple[str, ...]


class Automaton:
    """States and labeled moves; subclasses give ``start``, ``moves`` and ``final``."""

    start: Hashable

    def moves(self, state) -> set[str]:
        """The actions allowed in ``state`` (``END`` if a run may stop there)."""
        raise NotImplementedError

    def after(self, state, action: str) -> Hashable:
        raise NotImplementedError

    def complete(self, path: Path) -> bool:
        """Some run contains ``path`` in order (extra actions allowed)."""
        seen, stack = set(), [(self.start, 0)]
        while stack:
            state, i = stack.pop()
            if (state, i) in seen:
                continue
            seen.add((state, i))
            for a in self.moves(state):
                if a == END:
                    if i == len(path):
                        return True
                else:
                    stack.append((self.after(state, a), i + (i < len(path) and a == path[i])))
        return False

    def allowed(self, path: Path) -> list[set[str]]:
        """The next steps allowed at each prefix of ``path``, up to where the model stops."""
        state, found = self.start, []
        for action in (*path, END):
            found.append(self.moves(state))
            if action == END or action not in found[-1]:
                break
            state = self.after(state, action)
        return found


class Trie(Automaton):
    """A finite set of paths; the state is the prefix."""

    start = ()

    def __init__(self, paths: Iterable[Path]) -> None:
        self.next: dict[Path, set[str]] = defaultdict(set)
        for path in paths:
            for i, action in enumerate((*path, END)):
                self.next[path[:i]].add(action)

    def moves(self, state) -> set[str]:
        return self.next[state]

    def after(self, state, action: str) -> Hashable:
        return (*state, action)


class Dfg(Automaton):
    """A directly-follows graph; the state is the last action."""

    start = ""

    def __init__(self, log: Sequence[Path], min_share: float) -> None:
        arcs: Counter = Counter()
        for path in log:
            arcs.update(set(zip(("", *path), (*path, END), strict=True)))
        self.next: dict[str, set[str]] = defaultdict(set)
        for (a, b), n in arcs.items():
            if n / len(log) >= min_share:
                self.next[a].add(b)

    def moves(self, state) -> set[str]:
        return self.next[state]

    def after(self, state, action: str) -> Hashable:
        return action


def evaluate(models, routes, items) -> dict[str, float]:
    followed: dict[tuple[str, Path], set[str]] = defaultdict(set)
    for item, r in zip(items, routes, strict=True):
        for i, action in enumerate((*item.actions, END)):
            followed[r, item.actions[:i]].add(action)
    done = exact = observed = allowed_total = prefixes = 0
    for item, r in zip(items, routes, strict=True):
        if r not in models:
            continue
        done += models[r].complete(item.actions)
        allowed = models[r].allowed(item.actions)
        exact += len(allowed) == len(item.actions) + 1 and END in allowed[-1]
        for i, steps in enumerate(allowed):
            observed += len(steps & followed[r, item.actions[:i]])
            allowed_total += len(steps)
            prefixes += 1
    return {
        "complete": done / len(items),
        "exact": exact / len(items),
        "precision": observed / allowed_total,
        "allowed": allowed_total / prefixes,
    }
