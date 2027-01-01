"""Shared helpers: read the trial records, split by image and check for leakage."""

import io
import tarfile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

import config

# Position of each value we use in a 17-number behavioural record. All of them
# are already counted from 0 in the way we need, so never subtract 1.
RECORD_COLUMNS = {
    "image_index": 0,  # row in the image file, not a COCO website ID
    "subject": 1,
    "session": 2,  # 1 to 40
    "global_trial": 5,  # row in the voxel file
    "is_shared1000": 16,
}


def read_trial_records(tar_path):
    """Read one tar file and return a table with one row per trial."""
    records = []
    with tarfile.open(tar_path) as tar:
        for member in tar:
            # Each trial also has past_behav, future_behav and olds_behav files.
            # The dot before "behav" is what leaves those three out.
            if member.name.endswith(".behav.npy"):
                file_bytes = tar.extractfile(member).read()
                record = np.load(io.BytesIO(file_bytes), allow_pickle=False)
                records.append(record.reshape(17))

    records = np.array(records)
    table = pd.DataFrame(
        {name: records[:, column] for name, column in RECORD_COLUMNS.items()}
    )
    # Converting to whole numbers would hide a missing or fractional value.
    if not (table % 1 == 0).all(axis=None):
        raise ValueError(f"{tar_path} has values that are not whole numbers")
    return table.astype(int)


def build_trial_table():
    """Combine the 40 training files and the test file into one table."""
    tables = []
    for number, path in enumerate(config.TRAIN_FILES):
        table = read_trial_records(config.DATA_DIR / path)
        # File 0.tar should hold session 1, 1.tar session 2, and so on.
        if not (table["session"] == number + 1).all():
            raise ValueError(f"{path} should only contain session {number + 1}")
        table.insert(0, "split", "train")
        tables.append(table)

    test_table = read_trial_records(config.DATA_DIR / config.TEST_FILE)
    test_table.insert(0, "split", "test")
    tables.append(test_table)
    return pd.concat(tables, ignore_index=True)


def check_trial_table(trials):
    """Stop if any index is out of range, repeated or inconsistent."""
    # -1 means "missing" in these records, and these range checks catch it.
    if not trials["global_trial"].between(0, config.EXPECTED_VOXEL_SHAPE[0] - 1).all():
        raise ValueError("a global_trial is outside the voxel file")
    if not trials["image_index"].between(0, config.EXPECTED_IMAGE_SHAPE[0] - 1).all():
        raise ValueError("an image_index is outside the image file")
    if not trials["global_trial"].is_unique:
        raise ValueError("a global_trial appears more than once")
    if not (trials["subject"] == 1).all():
        raise ValueError("a trial belongs to another participant")
    session_from_trial = trials["global_trial"] // config.TRIALS_PER_SESSION + 1
    if not (session_from_trial == trials["session"]).all():
        raise ValueError("global_trial and session disagree")


def split_train_validation(train_trials, seed=config.SEED):
    """Move 10% of the unique training images, with all repeats, to validation."""
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=config.VALIDATION_SHARE, random_state=seed
    )
    # Grouping by image keeps repeats together. Splitting by trial would put the
    # same photo on both sides and make the validation score look too good.
    train_rows, validation_rows = next(
        splitter.split(train_trials, groups=train_trials["image_index"])
    )
    return train_trials.iloc[train_rows], train_trials.iloc[validation_rows]


def check_no_leakage(train, validation, test):
    """Stop if any test or validation information could reach training."""
    train_images = set(train["image_index"])
    validation_images = set(validation["image_index"])
    test_images = set(test["image_index"])

    if not train_images.isdisjoint(validation_images):
        raise ValueError("leakage: train and validation share an image")
    if not train_images.isdisjoint(test_images):
        raise ValueError("leakage: train and test share an image")
    if not validation_images.isdisjoint(test_images):
        raise ValueError("leakage: validation and test share an image")
    if not set(train["global_trial"]).isdisjoint(test["global_trial"]):
        raise ValueError("leakage: train and test share a trial")
    if (train["is_shared1000"] == 1).any():
        raise ValueError("leakage: a shared-1000 image is in train")
    if not (test["is_shared1000"] == 1).all():
        raise ValueError("leakage: a test image is not a shared-1000 image")


def find_embedding_rows(image_indexes, embedding_index):
    """Return the row of the embedding file that holds each photo.

    embedding_index is the saved, sorted list of which photo each row belongs to.
    """
    rows = np.searchsorted(embedding_index, image_indexes)
    # searchsorted always returns a position, even for a photo that is absent.
    rows = np.minimum(rows, len(embedding_index) - 1)
    if not np.array_equal(embedding_index[rows], image_indexes):
        raise ValueError("a photo has no saved embedding")
    return rows


def average_repeats(predictions, image_indexes):
    """Average the predictions for repeats of the same photo.

    Returns one row per photo, and the photo that each row belongs to.
    """
    unique_images, group = np.unique(image_indexes, return_inverse=True)
    averages = np.zeros((len(unique_images), predictions.shape[1]))
    np.add.at(averages, group, predictions)
    repeat_counts = np.bincount(group)
    return averages / repeat_counts[:, None], unique_images


def load_voxels(voxels, rows):
    """Read the chosen trials from the voxel file, in the order of rows.

    The file is read one session at a time, which is much faster than asking h5py
    for thousands of scattered rows.
    """
    rows = np.asarray(rows)
    chosen = np.empty((len(rows), voxels.shape[1]), dtype=np.float32)
    for start in np.unique(rows // config.TRIALS_PER_SESSION) * config.TRIALS_PER_SESSION:
        in_session = (rows >= start) & (rows < start + config.TRIALS_PER_SESSION)
        session_voxels = voxels[start : start + config.TRIALS_PER_SESSION]
        chosen[in_session] = session_voxels[rows[in_session] - start]
    return chosen


def scale_within_sessions(train_voxels, train_sessions, other_voxels, other_sessions):
    """Scale each voxel separately in each session, changing both arrays in place.

    The averages come from training trials only, and are then applied to the other
    trials of the same session.
    """
    if not set(other_sessions) <= set(train_sessions):
        raise ValueError("a session has no training trials to learn its scaling from")
    for session in np.unique(train_sessions):
        in_train = train_sessions == session
        mean = train_voxels[in_train].mean(axis=0)
        spread = train_voxels[in_train].std(axis=0)
        spread[spread == 0] = 1  # a voxel that never changes stays at zero
        train_voxels[in_train] = (train_voxels[in_train] - mean) / spread
        in_other = other_sessions == session
        other_voxels[in_other] = (other_voxels[in_other] - mean) / spread
