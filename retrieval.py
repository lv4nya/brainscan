"""Score how well predicted embeddings pick out the right photo.

Run this after make_embeddings.py to score the mean baseline on validation data:
    python retrieval.py
"""

import sys

import numpy as np
import pandas as pd

import config
import data_utils


def scale_to_length_one(vectors):
    """Divide each row by its length, so only its direction matters."""
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    # A missing value or an all-zero row would give a meaningless ranking that
    # can still look like chance, so stop instead.
    if not np.isfinite(lengths).all() or (lengths == 0).any():
        raise ValueError("a vector is all zeros or has missing values")
    return vectors / lengths


def find_similarity(predictions, candidates):
    """Return the cosine similarity of every prediction to every photo.

    Rows are brain predictions and columns are photos. Row i and column i must
    belong to the same photo.
    """
    if predictions.shape != candidates.shape:
        raise ValueError("there should be one prediction for each photo")
    return scale_to_length_one(predictions) @ scale_to_length_one(candidates).T


def top1_accuracy(predictions, candidates):
    """Return the share of predictions whose most similar photo is the right one."""
    similarity = find_similarity(predictions, candidates)
    # axis=1 picks the best photo for each brain prediction. axis=0 would pick the
    # best brain prediction for each photo, which is a different task.
    chosen_photos = similarity.argmax(axis=1)
    return np.mean(chosen_photos == np.arange(len(candidates)))


def make_draws(photo_count):
    """Choose the random sets of photos. The same settings give the same draws."""
    random_generator = np.random.default_rng(config.SEED)
    return np.array([
        random_generator.choice(photo_count, config.CANDIDATE_COUNT, replace=False)
        for _ in range(config.DRAW_COUNT)
    ])


def top1_for_each_draw(predictions, candidates, draws):
    """Return one top-1 accuracy for each draw of photos."""
    return np.array([top1_accuracy(predictions[draw], candidates[draw]) for draw in draws])


def percentile_ranks(predictions, candidates):
    """Return, for each prediction, the share of wrong photos ranked below the right one.

    0.5 on average is chance and 1.0 is perfect. This works for any number of photos.
    """
    similarity = find_similarity(predictions, candidates)
    true_similarity = np.diag(similarity)[:, None]
    # The right photo never scores below itself, so it is not counted here.
    wrong_photos_below = (similarity < true_similarity).sum(axis=1)
    return wrong_photos_below / (len(candidates) - 1)


def predict_mean(train_embeddings, prediction_count):
    """Mean baseline: ignore the brain and always predict the average embedding."""
    return np.tile(train_embeddings.mean(axis=0), (prediction_count, 1))


def main():
    """Score the mean baseline on validation photos. Test photos are never used."""
    trials = pd.read_csv(config.TRIAL_TABLE_FILE)
    train = trials[trials["split"] == "train"]
    train, validation = data_utils.split_train_validation(train)

    embeddings = np.load(config.EMBEDDINGS_FILE)
    embedding_index = np.load(config.EMBEDDING_INDEX_FILE)
    train_rows = data_utils.find_embedding_rows(train["image_index"], embedding_index)

    predictions = predict_mean(embeddings[train_rows], len(validation))
    predictions, validation_images = data_utils.average_repeats(
        predictions, validation["image_index"]
    )
    validation_rows = data_utils.find_embedding_rows(validation_images, embedding_index)
    ranks = percentile_ranks(predictions, embeddings[validation_rows])

    print("Mean baseline on validation photos (not a test result)")
    print(f"  Training trials used:    {len(train)}")
    print(f"  Validation photos:       {len(validation_images)}")
    print(f"  Average percentile rank: {ranks.mean():.4f} (chance is 0.5)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
