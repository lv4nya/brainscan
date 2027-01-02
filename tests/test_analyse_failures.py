"""Tests for the failure analysis, using a tiny ranking that can be checked by hand."""

import sys
from pathlib import Path

import numpy as np
import pytest

# Let the tests import the scripts in the folder above this one.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analyse_failures


@pytest.fixture
def saved():
    """Four photos. Photo 0 is chosen for the first three, and photo 3 for the last."""
    return {
        "photos": np.eye(4),
        "predictions": np.array([
            [1.0, 0.0, 0.0, 0.0],  # right
            [0.9, 0.5, 0.0, 0.0],  # wrong: photo 1 comes second
            [0.9, 0.5, 0.1, 0.2],  # wrong: photo 2 comes last
            [0.0, 0.0, 0.0, 1.0],  # right
        ]),
        "image_index": np.array([10, 20, 30, 40]),
        "draws": np.array([[0, 1, 2, 3], [0, 1, 2, 3]]),
    }


def test_places_and_choices(saved):
    _, places, choices = analyse_failures.rank_photos(saved, saved["draws"][0])
    assert places.tolist() == [1, 2, 4, 1]
    assert choices.tolist() == [0, 0, 0, 3]


def test_places_are_grouped_without_gaps():
    places = np.arange(1, 301)
    expected = [1 / 300, 4 / 300, 5 / 300, 40 / 300, 50 / 300, 200 / 300]
    assert analyse_failures.group_places(places) == pytest.approx(expected)


def test_popular_photos_are_counted(saved):
    popular = analyse_failures.find_popular_photos(saved)
    assert popular["most_choices_per_draw_for_one_photo"] == 3
    assert popular["photos_never_chosen"] == 2
    assert popular["photos_offered"] == 4


def test_examples_follow_their_rules_and_report_photo_numbers(saved):
    examples = analyse_failures.choose_examples(saved)
    assert examples["worst"][0] == {"right": 30, "chosen": 10, "place": 4}
    assert {example["right"] for example in examples["best"][:2]} == {10, 40}
    assert {example["right"] for example in examples["mistakes"]} == {20, 30}
    assert examples == analyse_failures.choose_examples(saved)
