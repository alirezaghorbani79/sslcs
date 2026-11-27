import pytest

from sslcs.eval.agreement import Metric, krippendorff_alpha, weighted_kappa

# Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability", worked example: 4 coders,
# 12 units, values 1-5, missing data. Published results: nominal 0.743, ordinal 0.815,
# interval 0.849.
EXAMPLE = {
    "A": [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None],
    "B": [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3],
    "C": [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None],
    "D": [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None],
}
RATINGS = {
    coder: {f"u{i}": v for i, v in enumerate(values) if v is not None}
    for coder, values in EXAMPLE.items()
}


@pytest.mark.parametrize(
    ("metric", "expected"), [("nominal", 0.743), ("ordinal", 0.815), ("interval", 0.849)]
)
def test_alpha_reproduces_krippendorffs_worked_example(metric: Metric, expected: float) -> None:
    assert krippendorff_alpha(RATINGS, metric) == pytest.approx(expected, abs=5e-4)


def test_alpha_perfect_agreement_and_errors() -> None:
    same = {"a": {"x": 1, "y": 3}, "b": {"x": 1, "y": 3}}
    assert krippendorff_alpha(same) == pytest.approx(1.0)
    with pytest.raises(ValueError, match="no variation"):
        krippendorff_alpha({"a": {"x": 2, "y": 2}, "b": {"x": 2, "y": 2}})
    with pytest.raises(ValueError, match="pairable"):
        krippendorff_alpha({"a": {"x": 2}, "b": {"y": 3}})  # no unit rated twice


def test_weighted_kappa() -> None:
    cats = [1, 2, 3, 4, 5]
    assert weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5], cats) == pytest.approx(1.0)
    # by hand: weights ((i - j) / 4)^2; observed disagreement 1/64, chance 11/32 -> 21/22
    assert weighted_kappa([1, 3, 5, 5], [1, 4, 5, 5], cats) == pytest.approx(21 / 22)
    assert weighted_kappa([1, 5], [5, 1], cats) < 0
    with pytest.raises(ValueError, match="same, non-empty"):
        weighted_kappa([1], [1, 2], cats)
    with pytest.raises(ValueError, match="no variation"):
        weighted_kappa([3, 3], [3, 3], cats)
    with pytest.raises(ValueError, match="two categories"):
        weighted_kappa([1], [1], [1])
