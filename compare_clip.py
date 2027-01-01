"""Compare the larger CLIP model with the current one on validation photos.

Run `python make_embeddings.py --large` first, then:
    python compare_clip.py

Both models use the same brain data, photos and random draws. Each gets its own best
alpha. The larger one is kept only if it passes the rule in compare_changes.py.
"""

import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

import compare_changes
import config
import data_utils
import retrieval

ALPHAS = [3e3, 1e4, 3e4, 1e5]


def load_embeddings():
    """Load both sets of embeddings and check that their rows match."""
    index = np.load(config.EMBEDDING_INDEX_FILE)
    if not np.array_equal(index, np.load(config.LARGE_EMBEDDING_INDEX_FILE)):
        raise ValueError("the two embedding files cover different photos")
    return index, {
        "current": np.load(config.EMBEDDINGS_FILE),
        "larger": np.load(config.LARGE_EMBEDDINGS_FILE),
    }


def score_split(trials, seed, index, embeddings):
    """Return top-1 for each CLIP model and alpha on one split."""
    train, validation, train_voxels, validation_voxels = compare_changes.load_split(
        trials, seed, "all sessions together"
    )
    train_rows = data_utils.find_embedding_rows(train["image_index"], index)
    photo_ids = np.unique(validation["image_index"])
    photo_rows = data_utils.find_embedding_rows(photo_ids, index)
    draws = retrieval.make_draws(len(photo_ids))

    # Ridge predicts every number separately, so fitting both models' numbers side by
    # side gives the same answer as two fits, in about half the time.
    both_targets = np.hstack([vectors[train_rows] for vectors in embeddings.values()])
    scores = {}
    for alpha in ALPHAS:
        both = Ridge(alpha=alpha).fit(train_voxels, both_targets).predict(validation_voxels)
        both, _ = data_utils.average_repeats(both, validation["image_index"])
        start = 0
        for name, vectors in embeddings.items():
            stop = start + vectors.shape[1]
            mean = both_targets[:, start:stop].mean(axis=0)
            predictions, photos = both[:, start:stop] - mean, vectors[photo_rows] - mean
            top1 = retrieval.top1_for_each_draw(predictions, photos, draws).mean()
            rank = retrieval.percentile_ranks(predictions, photos).mean()
            scores[(name, alpha)] = top1
            print(f"seed {seed:<3} {name:<8} alpha {alpha:<7.0f} "
                  f"top-1 {top1:.1%}  percentile {rank:.4f}", flush=True)
            start = stop
    return scores


def main():
    """Score both CLIP models on every split, then apply the rule."""
    trials = pd.read_csv(config.TRIAL_TABLE_FILE)
    trials = trials[trials["split"] == "train"]  # never the official test photos
    index, embeddings = load_embeddings()
    top1 = {}
    for seed in compare_changes.SPLIT_SEEDS:
        for setting, score in score_split(trials, seed, index, embeddings).items():
            top1.setdefault(setting, []).append(score)

    print("\nBest alpha for each CLIP model, average top-1 of 300 over the splits")
    best = {}
    for name in embeddings:
        alpha = max(ALPHAS, key=lambda value: np.mean(top1[(name, value)]))
        best[name] = top1[(name, alpha)]
        edge = "  (at the edge of the grid)" if alpha in (ALPHAS[0], ALPHAS[-1]) else ""
        print(f"  {name:<8} alpha {alpha:<7.0f} {np.mean(best[name]):.1%}{edge}")
    gains = np.array(best["larger"]) - np.array(best["current"])
    print(f"  Gain: {gains.mean() * 100:+.1f} points, better in {np.sum(gains > 0)} of {len(gains)}")
    passed = compare_changes.is_better(best["larger"], best["current"])
    print(f"  Rule: {'KEEP the larger model' if passed else 'no clear gain, keep the current model'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
