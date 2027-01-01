"""Test two possible improvements on validation photos, using all 40 sessions.

1. Scale voxels within each session, instead of over all sessions together.
2. Search alpha more finely around the current choice.

    python compare_changes.py

The rule was set before seeing any result: keep a change only if top-1 improves
in every split, and by at least 1 percentage point on average.
"""

import sys

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import config
import data_utils
import retrieval

SPLIT_SEEDS = [config.SEED, 1, 2, 3]
ALPHAS = [3e3, 1e4, 3e4]
CURRENT = ("all sessions together", 1e4)
SMALLEST_GAIN = 0.01


def load_split(trials, seed, scaling):
    """Load one split, with its voxels scaled in the chosen way."""
    train, validation = data_utils.split_train_validation(trials, seed)
    with h5py.File(config.DATA_DIR / config.VOXEL_FILE) as voxel_file:
        voxels = voxel_file["betas"]
        train_voxels = data_utils.load_voxels(voxels, train["global_trial"])
        validation_voxels = data_utils.load_voxels(voxels, validation["global_trial"])
    if scaling == "within each session":
        data_utils.scale_within_sessions(
            train_voxels, train["session"].to_numpy(),
            validation_voxels, validation["session"].to_numpy(),
        )
    else:
        scaler = StandardScaler(copy=False)
        train_voxels = scaler.fit_transform(train_voxels)
        validation_voxels = scaler.transform(validation_voxels)
    return train, validation, train_voxels, validation_voxels


def score_split(trials, seed, scaling):
    """Return (top-1, percentile rank) for each alpha on one split."""
    train, validation, train_voxels, validation_voxels = load_split(trials, seed, scaling)
    embeddings = np.load(config.EMBEDDINGS_FILE)
    index = np.load(config.EMBEDDING_INDEX_FILE)
    targets = embeddings[data_utils.find_embedding_rows(train["image_index"], index)]
    photo_ids = np.unique(validation["image_index"])
    photos = embeddings[data_utils.find_embedding_rows(photo_ids, index)] - targets.mean(axis=0)
    draws = retrieval.make_draws(len(photos))  # the same draws for every setting

    scores = {}
    for alpha in ALPHAS:
        predictions = Ridge(alpha=alpha).fit(train_voxels, targets).predict(validation_voxels)
        predictions, _ = data_utils.average_repeats(predictions, validation["image_index"])
        predictions -= targets.mean(axis=0)
        top1 = retrieval.top1_for_each_draw(predictions, photos, draws).mean()
        rank = retrieval.percentile_ranks(predictions, photos).mean()
        scores[(scaling, alpha)] = (top1, rank)
        print(f"seed {seed:<3} {scaling:<22} alpha {alpha:<6.0f} "
              f"top-1 {top1:.1%}  percentile {rank:.4f}", flush=True)
    return scores


def is_better(new_scores, old_scores):
    """Apply the rule: better in every split, and by enough on average."""
    gains = np.array(new_scores) - np.array(old_scores)
    return bool((gains > 0).all() and gains.mean() >= SMALLEST_GAIN)


def main():
    """Score every combination on every split, then apply the rule."""
    trials = pd.read_csv(config.TRIAL_TABLE_FILE)
    trials = trials[trials["split"] == "train"]  # never the official test photos
    top1 = {}
    for seed in SPLIT_SEEDS:
        for scaling in ["all sessions together", "within each session"]:
            for setting, (score, _) in score_split(trials, seed, scaling).items():
                top1.setdefault(setting, []).append(score)

    print("\nAverage top-1 of 300 over the splits, compared with the current settings")
    for setting, scores in sorted(top1.items(), key=lambda item: -np.mean(item[1])):
        gain = np.mean(scores) - np.mean(top1[CURRENT])
        wins = np.sum(np.array(scores) > np.array(top1[CURRENT]))
        verdict = "current" if setting == CURRENT else (
            "KEEP" if is_better(scores, top1[CURRENT]) else "no clear gain")
        print(f"  {setting[0]:<22} alpha {setting[1]:<6.0f} {np.mean(scores):.1%}  "
              f"{gain * 100:+.1f} points, better in {wins} of {len(scores)}  {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
