"""Tests for the comparison of possible improvements, using made-up numbers."""

import sys
from pathlib import Path

import numpy as np
import pytest

# Let the tests import the scripts in the folder above this one.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import compare_changes
import data_utils


def test_each_session_is_scaled_with_its_own_training_trials():
    random_generator = np.random.default_rng(0)
    train_sessions = np.array([1, 2] * 200)
    train = random_generator.normal(size=(400, 3)) * 2 + train_sessions[:, None] * 10
    other_sessions = np.array([1, 2])
    other = np.array([[10.0] * 3, [100.0] * 3])
    first_session = train[train_sessions == 1]
    expected = (10 - first_session.mean(axis=0)) / first_session.std(axis=0)

    data_utils.scale_within_sessions(train, train_sessions, other, other_sessions)
    for session in [1, 2]:
        scaled = train[train_sessions == session]
        np.testing.assert_allclose(scaled.mean(axis=0), 0, atol=1e-9)
        np.testing.assert_allclose(scaled.std(axis=0), 1)
    np.testing.assert_allclose(other[0], expected)
    assert (other[1] > 30).all()  # an unusual validation value stays unusual


def test_a_session_without_training_trials_is_rejected():
    with pytest.raises(ValueError, match="no training trials"):
        data_utils.scale_within_sessions(
            np.ones((2, 3)), np.array([1, 1]), np.ones((1, 3)), np.array([2])
        )


@pytest.mark.parametrize("new_scores, expected", [
    ([0.52, 0.53, 0.54, 0.53], True),
    ([0.60, 0.60, 0.60, 0.49], False),  # worse in one split
    ([0.505, 0.505, 0.505, 0.505], False),  # the gain is too small
])
def test_the_rule_needs_a_gain_in_every_split_and_a_clear_average(new_scores, expected):
    assert compare_changes.is_better(new_scores, [0.5, 0.5, 0.5, 0.5]) is expected
