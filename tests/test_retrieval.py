"""Tests for the retrieval metric, using made-up numbers only."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Let the tests import the scripts in the folder above this one.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
import data_utils
import retrieval

CHANCE = 1 / 300


@pytest.fixture
def photos():
    """Made-up embeddings for 1,000 photos."""
    return np.random.default_rng(1).normal(size=(1000, 16))


def test_perfect_predictions_score_100_percent(photos):
    draws = retrieval.make_draws(len(photos))
    # Multiplying by 5 changes the length but not the direction.
    scores = retrieval.top1_for_each_draw(photos * 5, photos, draws)
    assert (scores == 1).all()
    assert (retrieval.percentile_ranks(photos, photos) == 1).all()


def test_opposite_predictions_get_the_lowest_rank():
    photos = np.array([[1.0, 0.0], [-1.0, 0.1], [-1.0, -0.1]])
    predictions = np.array([[-1.0, 0.0], [-1.0, 0.1], [-1.0, -0.1]])
    assert retrieval.percentile_ranks(predictions, photos).tolist() == [0, 1, 1]


def test_random_predictions_score_close_to_chance():
    random_generator = np.random.default_rng(2)
    scores = [
        retrieval.top1_accuracy(
            random_generator.normal(size=(300, 16)), random_generator.normal(size=(300, 16))
        )
        for _ in range(1000)
    ]
    # Across 1,000 draws the average varies by about 0.0001, so 0.0005 is generous.
    assert np.mean(scores) == pytest.approx(CHANCE, abs=0.0005)


def test_mean_baseline_scores_exactly_chance_in_every_draw(photos):
    predictions = retrieval.predict_mean(photos[:500], len(photos))
    draws = retrieval.make_draws(len(photos))
    scores = retrieval.top1_for_each_draw(predictions, photos, draws)
    assert scores.tolist() == [CHANCE] * config.DRAW_COUNT
    assert retrieval.percentile_ranks(predictions, photos).mean() == pytest.approx(0.5)


def test_direction_is_brain_to_image():
    # Similarities, with brain predictions as rows and photos as columns:
    #            photo 0  photo 1  photo 2
    # brain 0      1.0      0.0      0.0    picks photo 0, right
    # brain 1      0.8      0.6      0.0    picks photo 0, wrong
    # brain 2      0.8      0.0      0.6    picks photo 0, wrong
    photos = np.eye(3)
    predictions = np.array([[1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [0.8, 0.0, 0.6]])
    brain_to_image = retrieval.top1_accuracy(predictions, photos)
    image_to_brain = retrieval.top1_accuracy(photos, predictions)
    assert brain_to_image == pytest.approx(1 / 3)
    assert image_to_brain == 1


def test_draws_are_repeatable_and_never_repeat_a_photo():
    draws = retrieval.make_draws(1000)
    assert draws.shape == (30, 300)
    assert np.array_equal(draws, retrieval.make_draws(1000))
    assert not np.array_equal(draws[0], draws[1])
    assert draws.min() >= 0 and draws.max() < 1000
    for draw in draws:
        assert len(set(draw)) == 300


@pytest.mark.parametrize("bad_value", [0.0, np.nan])
def test_empty_or_missing_predictions_are_rejected(bad_value):
    predictions = np.eye(3)
    predictions[1] = bad_value
    with pytest.raises(ValueError, match="all zeros or has missing"):
        retrieval.top1_accuracy(predictions, np.eye(3))


def test_different_numbers_of_predictions_and_photos_are_rejected():
    with pytest.raises(ValueError, match="one prediction for each photo"):
        retrieval.top1_accuracy(np.eye(3)[:2], np.eye(3))


def test_repeats_are_averaged_for_each_photo():
    predictions = np.array([[1.0, 0.0], [5.0, 5.0], [3.0, 2.0]])
    averages, images = data_utils.average_repeats(predictions, np.array([20, 10, 20]))
    assert images.tolist() == [10, 20]
    assert averages.tolist() == [[5.0, 5.0], [2.0, 1.0]]


def test_embedding_rows_are_found_by_photo_not_by_position():
    embedding_index = np.array([13, 20, 72999])
    rows = data_utils.find_embedding_rows(np.array([72999, 13, 13]), embedding_index)
    assert rows.tolist() == [2, 0, 0]
    for absent_photo in [5, 14, 73000]:
        with pytest.raises(ValueError, match="no saved embedding"):
            data_utils.find_embedding_rows(np.array([absent_photo]), embedding_index)


def test_script_scores_validation_and_never_uses_test_photos(monkeypatch, tmp_path, capsys):
    for name in ["TRIAL_TABLE_FILE", "EMBEDDINGS_FILE", "EMBEDDING_INDEX_FILE"]:
        monkeypatch.setattr(config, name, tmp_path / getattr(config, name).name)
    train_images = list(range(100)) * 3
    test_images = [500, 501]
    pd.DataFrame({
        "split": ["train"] * 300 + ["test"] * 2,
        "image_index": train_images + test_images,
    }).to_csv(config.TRIAL_TABLE_FILE, index=False)
    # The test photos have no embeddings here, so using one would raise an error.
    np.save(config.EMBEDDING_INDEX_FILE, np.arange(100))
    np.save(config.EMBEDDINGS_FILE, np.random.default_rng(0).normal(size=(100, 8)))

    assert retrieval.main() == 0
    printed = capsys.readouterr().out
    assert "Validation photos:       10" in printed
    assert "0.5000" in printed
