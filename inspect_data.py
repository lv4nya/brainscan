"""Check the downloaded data, print a summary and save outputs/trials.csv.

Run this after all 43 files are in data/:
    python inspect_data.py
"""

import sys

import h5py
import numpy as np

import config
import data_utils


def summarise_trials(trials, voxel_shape, image_shape):
    """Return (name, actual value, expected value) for every count we know."""
    train = trials[trials["split"] == "train"]
    test = trials[trials["split"] == "test"]
    return [
        ("Voxel array shape", voxel_shape, config.EXPECTED_VOXEL_SHAPE),
        ("Image array shape", image_shape, config.EXPECTED_IMAGE_SHAPE),
        ("Training trials", len(train), config.EXPECTED_TRAIN_TRIALS),
        ("Unique training images", train["image_index"].nunique(), config.EXPECTED_TRAIN_IMAGES),
        ("Test trials", len(test), config.EXPECTED_TEST_TRIALS),
        ("Unique test images", test["image_index"].nunique(), config.EXPECTED_TEST_IMAGES),
    ]


def print_summary(summary):
    """Print actual beside expected and return True if everything matches."""
    print(f"{'':<24}{'Actual':<24}{'Expected':<24}")
    for name, actual, expected in summary:
        note = "" if actual == expected else "  <-- DIFFERENT"
        print(f"{name:<24}{str(actual):<24}{str(expected):<24}{note}")
    return all(actual == expected for _, actual, expected in summary)


def find_voxel_averages(voxels, rows):
    """Return each voxel's mean and standard deviation over the chosen trials.

    The file is read one session at a time, so it never has to fit in memory.
    """
    is_chosen = np.zeros(voxels.shape[0], dtype=bool)
    is_chosen[rows] = True
    total = np.zeros(voxels.shape[1])
    total_of_squares = np.zeros(voxels.shape[1])

    for start in range(0, voxels.shape[0], config.TRIALS_PER_SESSION):
        stop = start + config.TRIALS_PER_SESSION
        block = voxels[start:stop].astype(np.float64)
        if not np.isfinite(block).all():
            raise ValueError(f"missing or infinite voxel values in rows {start} to {stop}")
        block = block[is_chosen[start:stop]]
        total += block.sum(axis=0)
        total_of_squares += (block**2).sum(axis=0)

    mean = total / len(rows)
    return mean, np.sqrt(total_of_squares / len(rows) - mean**2)


def print_normalisation(voxels, trials):
    """Show which trials the authors used to normalise the voxel file.

    Whichever trials they used will have a mean of 0 and a spread of 1.
    """
    print("\nVoxel normalisation (0 and 1 mean these trials were used)")
    for split in ["train", "test"]:
        rows = trials.loc[trials["split"] == split, "global_trial"].to_numpy()
        mean, spread = find_voxel_averages(voxels, rows)
        print(f"  {split:<6} largest mean {np.abs(mean).max():.4f}, "
              f"spread {spread.min():.4f} to {spread.max():.4f}")


def main():
    """Run every check, then save the trial table. Return 1 if counts differ."""
    print("Reading 41 tar files...")
    trials = data_utils.build_trial_table()

    with (
        h5py.File(config.DATA_DIR / config.VOXEL_FILE) as voxel_file,
        h5py.File(config.DATA_DIR / config.IMAGE_FILE) as image_file,
    ):
        voxels = voxel_file["betas"]
        images = image_file["images"]  # never load all of this: it is 22 GB
        if not print_summary(summarise_trials(trials, voxels.shape, images.shape)):
            print("\nSTOPPED: the data is not what the PRD expects. Investigate first.")
            return 1

        data_utils.check_trial_table(trials)
        print("\nIndexes: in range, unique, and each session number matches.")

        train = trials[trials["split"] == "train"]
        test = trials[trials["split"] == "test"]
        train, validation = data_utils.split_train_validation(train)
        data_utils.check_no_leakage(train, validation, test)
        print("Leakage: all six checks passed.")
        print(f"  train {len(train)} trials, {train['image_index'].nunique()} images")
        print(f"  validation {len(validation)} trials, {validation['image_index'].nunique()} images")
        print(f"  test {len(test)} trials, {test['image_index'].nunique()} images")

        print_normalisation(voxels, trials)
        print("Voxel values: none are missing or infinite.")

    config.OUTPUTS_DIR.mkdir(exist_ok=True)
    columns = ["split", "session", "global_trial", "image_index", "is_shared1000"]
    trials[columns].to_csv(config.TRIAL_TABLE_FILE, index=False)
    print(f"\nSaved {len(trials)} trials to {config.TRIAL_TABLE_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
