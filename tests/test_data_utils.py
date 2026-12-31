"""Tests for the trial table and leakage checks, using made-up records only."""

import io
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Let the tests import the scripts in the folder above this one.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
import data_utils
import inspect_data


def make_record(image_index, session, global_trial, is_shared1000):
    """Make one 17-number behavioural record. Unused values are -1 (missing)."""
    record = np.full((1, 17), -1.0)
    record[0, [0, 1, 2, 5, 16]] = [image_index, 1, session, global_trial, is_shared1000]
    return record


def write_tar(path, records):
    """Write a tar file laid out like the real ones, with the three decoy files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as tar:
        for number, record in enumerate(records):
            decoy = np.full((1, 17), 999.0)
            for ending, array in [("behav", record), ("past_behav", decoy),
                                  ("future_behav", decoy), ("olds_behav", decoy)]:
                file = io.BytesIO()
                np.save(file, array)
                member = tarfile.TarInfo(f"sample{number:09d}.{ending}.npy")
                member.size = file.tell()
                file.seek(0)
                tar.addfile(member, file)


def make_trials(image_indexes, first_trial, is_shared1000):
    """Make a small trial table with one row per image index."""
    return pd.DataFrame({
        "image_index": image_indexes,
        "subject": 1,
        "session": 1,
        "global_trial": range(first_trial, first_trial + len(image_indexes)),
        "is_shared1000": is_shared1000,
    })


@pytest.fixture
def clean_split():
    """Three small tables with no leakage."""
    return {
        "train": make_trials([10, 11, 10], 0, 0),
        "validation": make_trials([20, 21], 10, 0),
        "test": make_trials([30, 31], 20, 1),
    }


def test_only_the_behav_file_is_read_and_indexes_are_unchanged(tmp_path):
    write_tar(tmp_path / "0.tar", [make_record(0, 1, 0, 0), make_record(72999, 1, 749, 1)])
    table = data_utils.read_trial_records(tmp_path / "0.tar")
    assert table["image_index"].tolist() == [0, 72999]
    assert table["global_trial"].tolist() == [0, 749]
    assert table["is_shared1000"].tolist() == [0, 1]


@pytest.mark.parametrize("bad_value", [np.nan, 2.5])
def test_missing_or_fractional_values_stop_the_reader(tmp_path, bad_value):
    write_tar(tmp_path / "0.tar", [make_record(bad_value, 1, 0, 0)])
    with pytest.raises(ValueError, match="not whole numbers"):
        data_utils.read_trial_records(tmp_path / "0.tar")


def test_table_joins_train_and_new_test_files(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    for number, path in enumerate(config.TRAIN_FILES):
        write_tar(tmp_path / path, [make_record(number, number + 1, number * 750, 0)])
    write_tar(tmp_path / config.TEST_FILE, [make_record(500, 1, 5, 1)])

    trials = data_utils.build_trial_table()
    assert (trials["split"] == "train").sum() == 40
    assert trials.loc[trials["split"] == "test", "image_index"].tolist() == [500]
    data_utils.check_trial_table(trials)


def test_wrong_session_in_a_file_is_caught(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    write_tar(tmp_path / config.TRAIN_FILES[0], [make_record(1, 2, 750, 0)])
    with pytest.raises(ValueError, match="session 1"):
        data_utils.build_trial_table()


@pytest.mark.parametrize("column, bad_value, message", [
    ("global_trial", -1, "outside the voxel file"),
    ("global_trial", 30000, "outside the voxel file"),
    ("image_index", -1, "outside the image file"),
    ("image_index", 73000, "outside the image file"),
    ("global_trial", 1, "more than once"),
    ("subject", 2, "another participant"),
    ("session", 2, "disagree"),
])
def test_bad_trial_tables_are_caught(column, bad_value, message):
    trials = make_trials([10, 11, 12], 0, 0)
    data_utils.check_trial_table(trials)  # the unchanged table is fine
    trials.loc[0, column] = bad_value
    with pytest.raises(ValueError, match=message):
        data_utils.check_trial_table(trials)


def test_validation_split_keeps_repeats_together_and_is_repeatable():
    train = make_trials(list(range(100)) * 3, 0, 0)
    first_train, first_validation = data_utils.split_train_validation(train)
    _, second_validation = data_utils.split_train_validation(train)
    assert first_validation["image_index"].nunique() == 10
    assert len(first_validation) == 30
    assert len(first_train) == 270
    assert set(first_train["image_index"]).isdisjoint(first_validation["image_index"])
    assert first_validation.equals(second_validation)


def test_clean_split_passes(clean_split):
    data_utils.check_no_leakage(**clean_split)


@pytest.mark.parametrize("table, column, bad_value, message", [
    ("validation", "image_index", 10, "train and validation share an image"),
    ("test", "image_index", 10, "train and test share an image"),
    ("test", "image_index", 20, "validation and test share an image"),
    ("test", "global_trial", 0, "train and test share a trial"),
    ("train", "is_shared1000", 1, "shared-1000 image is in train"),
    ("test", "is_shared1000", 0, "not a shared-1000 image"),
])
def test_each_leakage_check_fails_on_a_leaky_example(
    clean_split, table, column, bad_value, message
):
    clean_split[table].loc[0, column] = bad_value
    with pytest.raises(ValueError, match=message):
        data_utils.check_no_leakage(**clean_split)


def test_voxel_averages_match_numpy_and_use_only_the_chosen_rows():
    voxels = np.random.default_rng(0).normal(size=(1600, 4)).astype(np.float32)
    rows = np.arange(0, 1600, 3)
    mean, spread = inspect_data.find_voxel_averages(voxels, rows)
    np.testing.assert_allclose(mean, voxels[rows].mean(axis=0), atol=1e-6)
    np.testing.assert_allclose(spread, voxels[rows].std(axis=0), atol=1e-6)


@pytest.mark.parametrize("bad_value", [np.nan, np.inf])
def test_missing_or_infinite_voxels_are_caught(bad_value):
    voxels = np.zeros((750, 4), dtype=np.float32)
    voxels[5, 2] = bad_value
    # The bad row is not in the chosen rows, but must still be reported.
    with pytest.raises(ValueError, match="missing or infinite"):
        inspect_data.find_voxel_averages(voxels, np.array([0, 1]))


def test_summary_reports_a_difference(capsys):
    assert inspect_data.print_summary([("Trials", 5, 5)])
    assert not inspect_data.print_summary([("Trials", 4, 5)])
    assert "DIFFERENT" in capsys.readouterr().out
