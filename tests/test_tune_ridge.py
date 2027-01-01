"""Tests for ridge tuning, using made-up brain data that contains a known signal."""

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

# Let the tests import the scripts in the folder above this one.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
import data_utils
import tune_ridge

TRIAL_COUNT = 1200


@pytest.fixture
def made_up_data(monkeypatch, tmp_path):
    """Save 2 sessions of fake trials whose voxels depend on the photo shown."""
    for name in ["TRIAL_TABLE_FILE", "EMBEDDINGS_FILE", "EMBEDDING_INDEX_FILE",
                 "VALIDATION_FILE"]:
        monkeypatch.setattr(config, name, tmp_path / getattr(config, name).name)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(config, "TRIALS_PER_SESSION", TRIAL_COUNT // 2)
    monkeypatch.setattr(config, "SESSION_COUNTS", [1, 2])

    random_generator = np.random.default_rng(0)
    embeddings = random_generator.normal(size=(400, 8)).astype(np.float32)
    photo_rows = random_generator.permutation(np.repeat(np.arange(400), 3))
    is_test = photo_rows >= 360
    signal = embeddings[photo_rows] @ random_generator.normal(size=(8, 30))
    voxels = signal + random_generator.normal(size=signal.shape) * 3
    # Any use of a test trial would put missing values into the model and fail.
    voxels[is_test] = np.nan

    with h5py.File(tmp_path / config.VOXEL_FILE, "w") as voxel_file:
        voxel_file["betas"] = voxels.astype(np.float32)
    np.save(config.EMBEDDINGS_FILE, embeddings)
    np.save(config.EMBEDDING_INDEX_FILE, np.arange(400) * 10)
    trials = pd.DataFrame({
        "split": np.where(is_test, "test", "train"),
        "session": np.arange(TRIAL_COUNT) // (TRIAL_COUNT // 2) + 1,
        "global_trial": np.arange(TRIAL_COUNT),
        "image_index": photo_rows * 10,
    })
    trials.to_csv(config.TRIAL_TABLE_FILE, index=False)
    return trials


def test_voxels_are_loaded_in_the_order_asked_for(monkeypatch):
    monkeypatch.setattr(config, "TRIALS_PER_SESSION", 4)
    voxels = np.arange(24, dtype=np.float32).reshape(12, 2)
    rows = [9, 0, 3, 11, 1]
    assert np.array_equal(data_utils.load_voxels(voxels, rows), voxels[rows])


def test_only_the_first_sessions_are_used(made_up_data):
    data = tune_ridge.load_data(1)
    first_session = made_up_data[
        (made_up_data["split"] == "train") & (made_up_data["session"] == 1)
    ]
    used = len(data["train_voxels"]) + len(data["validation_voxels"])
    assert used == len(first_session)


def test_scaler_is_fitted_on_training_trials_only(made_up_data):
    data = tune_ridge.load_data(2)
    assert np.abs(data["train_voxels"].mean(axis=0)).max() < 1e-5
    assert np.abs(data["train_voxels"].std(axis=0) - 1).max() < 1e-4
    # Validation trials were scaled with the training numbers, so they are not exact.
    assert np.abs(data["validation_voxels"].mean(axis=0)).max() > 1e-3


def test_ridge_finds_the_signal_and_the_controls_do_not(made_up_data):
    summary = tune_ridge.tune(2)
    assert summary["chosen"]["percentile_rank"] > 0.8
    assert summary["mean_baseline"] == pytest.approx(0.5)
    assert summary["shuffled_control"] == pytest.approx(0.5, abs=0.2)


def fake_scores(best_alpha):
    """Make a stand-in for try_alpha whose score peaks at best_alpha."""
    def try_alpha(data, alpha):
        rank = 1 - abs(np.log10(alpha) - np.log10(best_alpha)) / 100
        return [{"alpha": alpha, "centred": False, "percentile_rank": rank}]
    return try_alpha


@pytest.mark.parametrize("best_alpha", [1e1, 1e4, 1e8])
def test_grid_grows_until_the_best_alpha_is_inside_it(monkeypatch, best_alpha):
    monkeypatch.setattr(tune_ridge, "try_alpha", fake_scores(best_alpha))
    best, results, at_edge = tune_ridge.search_settings(data=None)
    tried = [result["alpha"] for result in results]
    assert best["alpha"] == pytest.approx(best_alpha)
    assert min(tried) < best["alpha"] < max(tried)
    assert not at_edge


def test_grid_stops_growing_at_the_limit_and_says_so(monkeypatch):
    monkeypatch.setattr(tune_ridge, "try_alpha", fake_scores(1e30))
    best, _, at_edge = tune_ridge.search_settings(data=None)
    assert best["alpha"] == pytest.approx(config.LARGEST_ALPHA)
    assert at_edge


def test_quick_mode_saves_nothing(made_up_data):
    assert tune_ridge.main(["--quick"]) == 0
    assert not config.VALIDATION_FILE.exists()


def test_full_run_is_repeatable_and_saves_every_score(made_up_data):
    assert tune_ridge.main([]) == 0
    first = json.loads(config.VALIDATION_FILE.read_text())
    assert tune_ridge.main([]) == 0
    assert json.loads(config.VALIDATION_FILE.read_text()) == first
    assert [item["sessions"] for item in first["session_counts"]] == [1, 2]
    for item in first["session_counts"]:
        assert len(item["all_results"]) >= 2 * len(config.RIDGE_ALPHAS)
        assert item["chosen"] in item["all_results"]
