"""Look for reasons to distrust the validation score, using training photos only.

The scoring and splitting here are written separately from retrieval.py and
data_utils.py, so a mistake in those files would show up as a disagreement:
    python check_leakage.py
"""

import json
import sys

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

import config
import data_utils

SPLIT_SEEDS = [1, 2, 3]  # new validation photos, not the ones used for tuning


def rank_true_photos(predictions, photos):
    """Return each true photo's place among all photos. 1 is first."""
    places = []
    for number, prediction in enumerate(predictions):
        similarity = photos @ prediction / np.linalg.norm(photos, axis=1)
        places.append(1 + np.sum(similarity > similarity[number]))
    return np.array(places)


def percentile(places, photo_count):
    """Turn places into the average share of wrong photos ranked below."""
    return np.mean((photo_count - places) / (photo_count - 1))


def top1_of_300(predictions, photos):
    """Return the average top-1 accuracy over 30 random sets of 300 photos."""
    random_generator = np.random.default_rng(0)
    scores = []
    for _ in range(30):
        chosen = random_generator.permutation(len(photos))[:300]
        scores.append(np.mean(rank_true_photos(predictions[chosen], photos[chosen]) == 1))
    return np.mean(scores)


def fit_split(trials, validation_images, embedding_of, alpha, shift=0):
    """Fit on the other photos. Return predictions and facts about the split.

    A shift pairs each training brain response with the photo from a later trial.
    """
    is_validation = trials["image_index"].isin(validation_images).to_numpy()
    train, validation = trials[~is_validation], trials[is_validation]
    shared_photos = set(train["image_index"]) & set(validation["image_index"])
    shared_trials = set(train["global_trial"]) & set(validation["global_trial"])

    with h5py.File(config.DATA_DIR / config.VOXEL_FILE) as voxel_file:
        voxels = voxel_file["betas"]
        train_voxels = data_utils.load_voxels(voxels, train["global_trial"])
        validation_voxels = data_utils.load_voxels(voxels, validation["global_trial"])
        # Read a few rows directly, to confirm the brain data is lined up.
        for row in [0, len(validation) // 2, len(validation) - 1]:
            direct = voxels[validation["global_trial"].iloc[row]]
            assert np.array_equal(direct, validation_voxels[row])

    mean, spread = train_voxels.mean(axis=0), train_voxels.std(axis=0)
    for part in [train_voxels, validation_voxels]:
        part -= mean  # changing the arrays in place saves over 1 GB of memory
        part /= spread
    targets = embedding_of.loc[train["image_index"]].to_numpy()
    model = Ridge(alpha=alpha).fit(train_voxels, np.roll(targets, shift, axis=0))
    predictions = model.predict(validation_voxels) - targets.mean(axis=0)
    predictions = pd.DataFrame(predictions, index=validation["image_index"].to_numpy())
    return predictions, targets.mean(axis=0), len(shared_photos), len(shared_trials)


def report(name, trials, validation_images, embedding_of, alpha, shift=0):
    """Fit one split and print its scores."""
    predictions, mean, shared_photos, shared_trials = fit_split(
        trials, validation_images, embedding_of, alpha, shift
    )
    photos = embedding_of.loc[validation_images].to_numpy() - mean
    averaged = predictions.groupby(level=0).mean().loc[validation_images].to_numpy()
    first_trial = predictions[~predictions.index.duplicated()].loc[validation_images].to_numpy()
    places = rank_true_photos(averaged, photos)
    count = len(photos)
    print(f"\n{name}")
    print(f"  Photos in both parts: {shared_photos}, trials in both parts: {shared_trials}")
    print(f"  Repeats averaged: percentile {percentile(places, count):.4f}, "
          f"top-1 of 300 {top1_of_300(averaged, photos):.1%}, "
          f"median place {np.median(places):.0f} of {count}")
    print(f"  Single trials:    percentile {percentile(rank_true_photos(first_trial, photos), count):.4f}, "
          f"top-1 of 300 {top1_of_300(first_trial, photos):.1%}", flush=True)
    return places


def main():
    """Run every check. The official test photos are never scored."""
    trials = pd.read_csv(config.TRIAL_TABLE_FILE)
    test_images = trials.loc[trials["split"] == "test", "image_index"].unique()
    trials = trials[trials["split"] == "train"]
    images = trials["image_index"].unique()
    embedding_of = pd.DataFrame(
        np.load(config.EMBEDDINGS_FILE), index=np.load(config.EMBEDDING_INDEX_FILE)
    )
    saved = json.loads(config.VALIDATION_FILE.read_text())["session_counts"][-1]
    alpha = saved["chosen"]["alpha"]
    print(f"Saved score, all sessions: {saved['chosen']['percentile_rank']:.4f}")

    _, tuning_split = data_utils.split_train_validation(trials)
    tuning_images = tuning_split["image_index"].unique()
    places = report("1. Same split, separate scoring code", trials, tuning_images, embedding_of, alpha)

    # Could the model succeed only by recognising near-copies of training photos?
    train_images = np.setdiff1d(images, tuning_images)
    train_vectors = embedding_of.loc[train_images].to_numpy()
    closest = (embedding_of.loc[tuning_images].to_numpy() @ train_vectors.T).max(axis=1)
    print("\n2. Near-copies (similarity to the closest training photo)")
    for limit in [0.99, 0.95, 0.90]:
        print(f"  Validation photos above {limit}: {np.sum(closest > limit)} of {len(closest)}")
    order = np.argsort(closest)
    for name, group in zip(["least", "middle", "most"], np.array_split(order, 3)):
        print(f"  Third {name} similar to training: percentile "
              f"{percentile(places[group], len(places)):.4f}")
    test_closest = (embedding_of.loc[test_images].to_numpy() @ embedding_of.loc[images].to_numpy().T).max(axis=1)
    print(f"  Test photos above 0.99: {np.sum(test_closest > 0.99)} of {len(test_closest)} (not scored)")

    report("3. Brain and photos misaligned by 375 trials (should be chance)",
           trials, tuning_images, embedding_of, alpha, shift=375)

    for seed in SPLIT_SEEDS:
        chosen = np.random.default_rng(seed).permutation(images)[:900]
        seen = np.isin(chosen, tuning_images).sum()
        report(f"4. New validation photos, seed {seed} ({seen} of 900 were used for tuning)",
               trials, chosen, embedding_of, alpha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
