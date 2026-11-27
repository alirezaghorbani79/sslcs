"""Names of evaluations, so that results scored in different ways never overwrite each other.

The name is the routing setup, plus ``+<merges file stem>`` when gold intents were merged, plus
``@test`` on the test split (``v2-embed+bitext@test``).
"""

from pathlib import Path
from typing import Final, Literal

type EvalSplit = Literal["dev", "test"]
EVAL_SPLITS: Final[tuple[EvalSplit, ...]] = ("dev", "test")
TEST_NOTE: Final = "evaluating on the TEST split: use it once, for the final configuration only"


def evaluation_name(setup: str, merges_file: Path | None = None, split: EvalSplit = "dev") -> str:
    name = setup if merges_file is None else f"{setup}+{merges_file.stem}"
    return name if split == "dev" else f"{name}@{split}"
