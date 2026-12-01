"""Unit tests for the naive sequential Barnard's tests."""

import numpy as np
import pytest

from sequentialized_barnard_tests import Decision, Hypothesis
from sequentialized_barnard_tests.sequential_barnard import (
    InvalidSequentialBarnardTest,
    MirroredNaiveSequentialBarnardTest,
    NaiveSequentialBarnardTest,
)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(n_max=0, alpha=0.05),
        dict(n_max=10, alpha=0.0),
        dict(n_max=10, alpha=1.0),
        dict(n_max=10, alpha=0.05, number_of_evals_per_test=0),
        dict(n_max=10, alpha=0.05, number_of_evals_per_test=11),
        dict(n_max=10.5, alpha=0.05),
    ],
)
def test_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        NaiveSequentialBarnardTest(Hypothesis.P0LessThanP1, **kwargs)


def test_non_bernoulli_data():
    test = NaiveSequentialBarnardTest(Hypothesis.P0LessThanP1, n_max=10, alpha=0.05)
    with pytest.raises(ValueError):
        test.step(1.2, 1)
    with pytest.raises(ValueError):
        test.run_on_sequence([0, 0], [1, 1, 1])


def test_alpha_used():
    valid = NaiveSequentialBarnardTest(
        Hypothesis.P0LessThanP1, n_max=100, alpha=0.05, number_of_evals_per_test=10
    )
    invalid = InvalidSequentialBarnardTest(
        Hypothesis.P0LessThanP1, n_max=100, alpha=0.05, number_of_evals_per_test=10
    )
    assert valid.alpha_used == pytest.approx(0.005)
    assert invalid.alpha_used == pytest.approx(0.05)


def test_only_tests_every_k_pairs():
    # n_max is large so alpha_used is tiny and the test does not stop early.
    test = NaiveSequentialBarnardTest(
        Hypothesis.P0LessThanP1, n_max=1000, alpha=0.05, number_of_evals_per_test=4
    )
    p_values = [test.step(0, 1).info["p_value"] for _ in range(8)]
    assert p_values[:3] == [None, None, None]
    assert p_values[3] is not None
    assert p_values[4:7] == [p_values[3]] * 3
    assert p_values[7] is not None and p_values[7] < p_values[3]


@pytest.mark.parametrize(
    ("alternative", "sequence_0", "sequence_1", "expected"),
    [
        # fmt: off
        (Hypothesis.P0LessThanP1, [0] * 10, [1] * 10, Decision.AcceptAlternative),
        (Hypothesis.P0MoreThanP1, [0] * 10, [1] * 10, Decision.FailToDecide),
        (Hypothesis.P0MoreThanP1, [1] * 10, [0] * 10, Decision.AcceptAlternative),
        (Hypothesis.P0LessThanP1, [0, 1] * 5, [1, 0] * 5, Decision.FailToDecide),
        # fmt: on
    ],
)
def test_decisions(alternative, sequence_0, sequence_1, expected):
    test = NaiveSequentialBarnardTest(alternative, n_max=10, alpha=0.05)
    assert test.run_on_sequence(sequence_0, sequence_1).decision == expected


def test_decision_is_kept_after_rejection():
    test = NaiveSequentialBarnardTest(Hypothesis.P0LessThanP1, n_max=20, alpha=0.05)
    for _ in range(10):
        test.step(0, 1)
    assert test.step(1, 0).decision == Decision.AcceptAlternative


def test_steps_beyond_n_max_warn():
    test = NaiveSequentialBarnardTest(Hypothesis.P0LessThanP1, n_max=2, alpha=0.05)
    test.step(0, 1)
    test.step(0, 1)
    with pytest.warns(UserWarning):
        test.step(0, 1)


def _false_positive_rate(test_class, n_sims=150, n_max=20, k=4, alpha=0.1):
    rng = np.random.default_rng(1234)
    test = test_class(Hypothesis.P0LessThanP1, alpha, n_max, k)
    rejections = 0
    for _ in range(n_sims):
        data = rng.binomial(1, 0.5, size=(n_max, 2))
        result = test.run_on_sequence(data[:, 0], data[:, 1])
        rejections += result.decision == Decision.AcceptAlternative
    return rejections / n_sims


def test_bonferroni_controls_false_positives():
    # Under the null (p0 == p1) the corrected test stays at or below alpha, while
    # testing at the nominal level after every look exceeds it.
    valid_rate = _false_positive_rate(NaiveSequentialBarnardTest)
    invalid_rate = _false_positive_rate(InvalidSequentialBarnardTest)
    assert valid_rate <= 0.1
    assert invalid_rate > valid_rate


@pytest.mark.parametrize(
    ("sequence_0", "sequence_1", "expected"),
    [
        ([0] * 10, [1] * 10, Decision.AcceptAlternative),
        ([1] * 10, [0] * 10, Decision.AcceptNull),
        ([0, 1] * 5, [1, 0] * 5, Decision.FailToDecide),
    ],
)
def test_mirrored(sequence_0, sequence_1, expected):
    test = MirroredNaiveSequentialBarnardTest(
        Hypothesis.P0LessThanP1, n_max=10, alpha=0.05
    )
    assert test.run_on_sequence(sequence_0, sequence_1).decision == expected


def test_mirrored_ranking_mode_halves_child_alpha():
    test = MirroredNaiveSequentialBarnardTest(
        Hypothesis.P0LessThanP1, n_max=10, alpha=0.05, inference_mode="ranking"
    )
    assert test._test_for_alternative.alpha_used == pytest.approx(0.0025)
    assert test._test_for_null.alpha_used == pytest.approx(0.0025)
