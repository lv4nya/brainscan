"""Tests for the final test and figures, using made-up brain data only."""

import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

# Let the tests import the scripts in the folder above this one.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import analyse_failures
import config
import final_test
import make_figures

PHOTOS, TRIALS = 400, 1200


@pytest.fixture
def project(monkeypatch, tmp_path):
    """Make a small project with its own Git repository and fake data."""
    for name in ["TRIAL_TABLE_FILE", "EMBEDDINGS_FILE", "EMBEDDING_INDEX_FILE",
                 "TEST_PREDICTIONS_FILE", "SESSIONS_FIGURE_FILE",
                 "RANK_FIGURE_FILE"]:
        monkeypatch.setattr(config, name, tmp_path / getattr(config, name).name)
    results = tmp_path / "results"
    results.mkdir()
    for name in ["VALIDATION_FILE", "TEST_RESULTS_FILE", "RESULTS_TABLE_FILE",
                 "FAILURE_SUMMARY_FILE"]:
        monkeypatch.setattr(config, name, results / getattr(config, name).name)
    for name in ["PROJECT_DIR", "DATA_DIR", "FIGURES_DIR"]:
        monkeypatch.setattr(config, name, tmp_path)
    monkeypatch.setattr(config, "TRIALS_PER_SESSION", TRIALS // 2)
    monkeypatch.setattr(config, "CANDIDATE_COUNT", 20)

    random_generator = np.random.default_rng(0)
    embeddings = random_generator.normal(size=(PHOTOS, 8)).astype(np.float32)
    photo_rows = random_generator.permutation(np.repeat(np.arange(PHOTOS), 3))
    signal = embeddings[photo_rows] @ random_generator.normal(size=(8, 30))
    voxels = signal + random_generator.normal(size=signal.shape) * 3
    with h5py.File(tmp_path / config.VOXEL_FILE, "w") as voxel_file:
        voxel_file["betas"] = voxels.astype(np.float32)
    np.save(config.EMBEDDINGS_FILE, embeddings)
    np.save(config.EMBEDDING_INDEX_FILE, np.arange(PHOTOS))
    is_test = photo_rows >= 340
    pd.DataFrame({
        "split": np.where(is_test, "test", "train"),
        "session": np.arange(TRIALS) // (TRIALS // 2) + 1,
        "global_trial": np.arange(TRIALS),
        "image_index": photo_rows,
        "is_shared1000": is_test.astype(int),
    }).sample(frac=1, random_state=0).to_csv(config.TRIAL_TABLE_FILE, index=False)

    chosen = {"alpha": 100.0, "centred": True}
    config.VALIDATION_FILE.write_text(json.dumps({
        "clip_model": config.CLIP_MODEL, "clip_weights": config.CLIP_WEIGHTS,
        "session_counts": [{"sessions": 1, "chosen": chosen}, {"sessions": 2, "chosen": chosen}],
    }))
    for command in [["init", "-q"], ["add", "results"],
                    ["-c", "user.name=test", "-c", "user.email=test@example.com",
                     "commit", "-q", "-m", "settings"]]:
        subprocess.run(["git", *command], cwd=tmp_path, check=True)
    return tmp_path


def test_final_test_records_everything_and_finds_the_signal(project):
    assert final_test.main([]) == 0
    report = json.loads(config.TEST_RESULTS_FILE.read_text())
    assert len(report["git_commit"]) == 40
    assert report["test_photos"] == 60 and report["test_trials"] == 180
    assert report["seed"] == 42 and report["clip_model"] == config.CLIP_MODEL
    first, both = report["session_counts"]
    assert first["training_trials"] < both["training_trials"] == 1020
    for item in report["session_counts"]:
        assert item["alpha"] == 100.0
        assert all(len(scores) == 30 for scores in item["draw_scores"].values())
        assert item["draw_scores"]["mean_baseline"] == [1 / 20] * 30
    averages = {name: np.mean(scores) for name, scores in both["draw_scores"].items()}
    assert averages["ridge_averaged"] > averages["ridge_single_trial"] > 0.2
    assert averages["ridge_shuffled"] < 0.15


def test_second_run_is_refused(project, capsys):
    config.TEST_RESULTS_FILE.write_text("{}")
    assert final_test.main([]) == 1
    assert "already been run" in capsys.readouterr().out
    assert config.TEST_RESULTS_FILE.read_text() == "{}"


def test_settings_must_be_committed_first(project):
    config.VALIDATION_FILE.write_text(config.VALIDATION_FILE.read_text() + "\n")
    with pytest.raises(ValueError, match="commit every change"):
        final_test.main([])
    assert not config.TEST_RESULTS_FILE.exists()


def test_leaky_data_stops_the_test(project):
    trials = pd.read_csv(config.TRIAL_TABLE_FILE)
    train_photo = trials.loc[trials["split"] == "train", "image_index"].iloc[0]
    trials.loc[trials.index[trials["split"] == "test"][0], "image_index"] = train_photo
    trials.to_csv(config.TRIAL_TABLE_FILE, index=False)
    with pytest.raises(ValueError, match="leakage"):
        final_test.main([])


def test_rehearsal_saves_nothing_and_never_reads_test_trials(project, capsys):
    trials = pd.read_csv(config.TRIAL_TABLE_FILE)
    test_rows = trials.loc[trials["split"] == "test", "global_trial"].to_numpy()
    with h5py.File(project / config.VOXEL_FILE, "r+") as voxel_file:
        voxels = voxel_file["betas"][:]
        voxels[test_rows] = np.nan  # using one of these would make ridge fail
        voxel_file["betas"][:] = voxels
    assert final_test.main(["--rehearsal"]) == 0
    assert "REHEARSAL" in capsys.readouterr().out
    assert not config.TEST_RESULTS_FILE.exists()
    assert not config.TEST_PREDICTIONS_FILE.exists()


def test_table_and_plot_come_from_the_results_file(project):
    scores = {"mean_baseline": [0.05] * 30, "ridge_shuffled": [0.04, 0.06] * 15,
              "ridge_averaged": [0.4, 0.6] * 15, "ridge_single_trial": [0.3] * 30}
    config.TEST_RESULTS_FILE.write_text(json.dumps({"chance": 0.05, "session_counts": [
        {"sessions": count, "training_trials": count * 1000, "draw_scores": scores}
        for count in [1, 2]
    ]}))
    assert make_figures.main() == 0
    table = config.RESULTS_TABLE_FILE.read_text(encoding="utf-8")
    assert "| **Ridge, repeats averaged** | 50.00% | ± 10.17 |" in table
    picture = config.SESSIONS_FIGURE_FILE.read_text(encoding="utf-8")
    assert "Chance" in picture and "50.0%" in picture
    assert "MindEye" not in picture


def test_failure_summary_agrees_with_the_final_score(project):
    final_test.main([])
    report = json.loads(config.TEST_RESULTS_FILE.read_text())
    analyse_failures.main()
    summary = json.loads(config.FAILURE_SUMMARY_FILE.read_text())
    scores = report["session_counts"][-1]["draw_scores"]["ridge_averaged"]
    assert summary["top1"] == pytest.approx(np.mean(scores))
    assert sum(summary["share_in_group"]) == pytest.approx(1)
    assert make_figures.main() == 0
    assert "Guessing" in config.RANK_FIGURE_FILE.read_text(encoding="utf-8")
