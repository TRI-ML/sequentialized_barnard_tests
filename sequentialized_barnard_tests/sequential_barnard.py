"""Naive sequentializations of Barnard's exact test.

These tests repeatedly run the batch Barnard's exact test (see
``sequentialized_barnard_tests.batch.BarnardExactTest``) on the data collected so
far. They are simple baselines to compare against STEP, Lai and SAVI.

``NaiveSequentialBarnardTest`` runs Barnard's test every
``number_of_evals_per_test`` pairs and applies a Bonferroni correction over the
planned looks, so its false positive rate stays below ``alpha`` for any stopping
time up to ``n_max``.

``InvalidSequentialBarnardTest`` does the same thing without the correction. It
repeatedly tests at the nominal level, so its false positive rate grows with the
number of looks. It is provided only to illustrate why the correction is needed and
must not be used to draw conclusions.
"""

import warnings
from typing import Union

import numpy as np

from sequentialized_barnard_tests.base import (
    Decision,
    Hypothesis,
    MirroredTestMixin,
    SequentialTestBase,
    TestResult,
)
from sequentialized_barnard_tests.batch import BarnardExactTest


class NaiveSequentialBarnardTest(SequentialTestBase):
    """Sequential Barnard's exact test with a Bonferroni correction.

    After every ``number_of_evals_per_test`` pairs of Bernoulli data, Barnard's exact
    test is run on all data collected so far at the level

        alpha_used = alpha * number_of_evals_per_test / n_max.

    The test is run at most ``n_max / number_of_evals_per_test`` times, so by the
    union bound the probability of ever rejecting a true null is at most ``alpha``.
    Once the alternative is accepted, the decision is kept for the rest of the
    sequence.

    Attributes:
        alternative: Specification of the alternative hypothesis.
        alpha: Nominal significance level of the sequential procedure.
        alpha_used: Significance level used for each individual Barnard's test.
        n_max: Maximal number of pairs the evaluator is willing to collect.
        number_of_evals_per_test: Number of new pairs between consecutive tests.
    """

    _bonferroni_correction = True

    def __init__(
        self,
        alternative: Hypothesis,
        alpha: float,
        n_max: int,
        number_of_evals_per_test: int = 1,
        verbose: bool = False,
    ) -> None:
        """Initializes the test object.

        Args:
            alternative: Specification of the alternative hypothesis.
            alpha: Significance level of the test. Must lie in (0., 1.).
            n_max: Maximal sequence length. Must be greater than 0.
            number_of_evals_per_test (optional): Run Barnard's test every this many
                pairs. Must lie in [1, n_max]. Defaults to 1.
            verbose (optional): If True, print the outputs to stdout. Defaults to False.

        Raises:
            ValueError: If the inputs are invalid.
        """
        if not (
            isinstance(n_max, (int, np.integer))
            and isinstance(number_of_evals_per_test, (int, np.integer))
            and n_max > 0
            and 0.0 < alpha < 1.0
            and 1 <= number_of_evals_per_test <= n_max
        ):
            raise ValueError(
                "Invalid inputs: MUST HAVE integer n_max > 0, alpha in (0., 1.), "
                "and integer number_of_evals_per_test in [1, n_max]."
            )
        self.alternative = alternative
        self.n_max = int(n_max)
        self.alpha = alpha
        self.number_of_evals_per_test = int(number_of_evals_per_test)
        self.reset(verbose)

    @property
    def alpha_used(self) -> float:
        """Significance level used for each individual Barnard's test."""
        if self._bonferroni_correction:
            return self.alpha * self.number_of_evals_per_test / self.n_max
        return self.alpha

    def step(
        self,
        datum_0: Union[bool, int, float],
        datum_1: Union[bool, int, float],
        verbose: bool = False,
    ) -> TestResult:
        """Runs the test on a single pair of Bernoulli data.

        Args:
            datum_0: Bernoulli datum from the first source.
            datum_1: Bernoulli datum from the second source.
            verbose (optional): If True, print the outputs to stdout. Defaults to False.

        Returns:
            TestResult: Result of the hypothesis test. ``info`` contains the current
            time, the significance level used per test, and the p-value of the most
            recent Barnard's test (None if no test has been run yet).

        Raises:
            ValueError: If the input data take non-Bernoulli values.
        """
        if not (datum_0 in [0, 1] and datum_1 in [0, 1]):
            raise ValueError("Input data are not interpretable as Bernoulli.")

        self._t += 1
        if self._t > self.n_max:
            warnings.warn(
                "Have exceeded the allowed number of evals; not updating internal states."
            )
            return TestResult(self._current_decision, self._info())

        self._sequence_0.append(int(datum_0))
        self._sequence_1.append(int(datum_1))

        if (
            self._current_decision == Decision.FailToDecide
            and self._t % self.number_of_evals_per_test == 0
        ):
            # Built at call time so a later change to alpha (for example by a
            # mirrored wrapper in ranking mode) is respected.
            batch_test = BarnardExactTest(self.alternative, self.alpha_used)
            result = batch_test.run_on_sequence(self._sequence_0, self._sequence_1)
            self._last_p_value = result.info["p_value"]
            self._current_decision = result.decision
            if verbose:
                print(
                    f"  t = {self._t}: Barnard's p-value {self._last_p_value:.5f} "
                    f"vs alpha_used {self.alpha_used:.5f}"
                )

        return TestResult(self._current_decision, self._info())

    def reset(self, verbose: bool = False) -> None:
        """Resets the test to its initial state.

        Args:
            verbose (optional): If True, print the outputs to stdout. Defaults to False.
        """
        self._t = 0
        self._sequence_0 = []
        self._sequence_1 = []
        self._last_p_value = None
        self._current_decision = Decision.FailToDecide
        if verbose:
            print(
                f"Reset the sequential Barnard's test: alpha_used = {self.alpha_used}"
            )

    def _info(self) -> dict:
        return {
            "Time": self._t,
            "alpha_used": self.alpha_used,
            "p_value": self._last_p_value,
        }


class InvalidSequentialBarnardTest(NaiveSequentialBarnardTest):
    """Sequential Barnard's exact test WITHOUT a multiple-testing correction.

    Identical to ``NaiveSequentialBarnardTest`` except that every look uses the
    nominal ``alpha``. Repeated testing inflates the false positive rate above
    ``alpha``, so this test is not valid. It exists as a reference point for
    comparisons only.
    """

    _bonferroni_correction = False


class MirroredNaiveSequentialBarnardTest(MirroredTestMixin, SequentialTestBase):
    """A pair of ``NaiveSequentialBarnardTest`` objects with mirrored alternatives.

    See ``MirroredTestMixin`` for how the decisions and ``inference_mode`` are
    interpreted.
    """

    _base_class = NaiveSequentialBarnardTest

    def step(
        self,
        datum_0: Union[bool, int, float],
        datum_1: Union[bool, int, float],
        verbose: bool = False,
    ) -> TestResult:
        """Runs both one-sided tests on a single pair of Bernoulli data.

        Args:
            datum_0: Bernoulli datum from the first source.
            datum_1: Bernoulli datum from the second source.
            verbose (optional): If True, print the outputs to stdout. Defaults to False.

        Returns:
            TestResult: Result of the hypothesis test.
        """
        result_for_alternative = self._test_for_alternative.step(
            datum_0, datum_1, verbose
        )
        result_for_null = self._test_for_null.step(datum_0, datum_1, verbose)

        info = {
            "result_for_alternative": result_for_alternative,
            "result_for_null": result_for_null,
        }
        if (not result_for_alternative.decision == Decision.FailToDecide) and (
            result_for_null.decision == Decision.FailToDecide
        ):
            decision = Decision.AcceptAlternative
        elif (not result_for_null.decision == Decision.FailToDecide) and (
            result_for_alternative.decision == Decision.FailToDecide
        ):
            decision = Decision.AcceptNull
        else:
            decision = Decision.FailToDecide

        return TestResult(decision, info)

    def reset(self, verbose: bool = False) -> None:
        """Resets both one-sided tests.

        Args:
            verbose (optional): If True, print the outputs to stdout. Defaults to False.
        """
        self._test_for_alternative.reset(verbose)
        self._test_for_null.reset(verbose)
