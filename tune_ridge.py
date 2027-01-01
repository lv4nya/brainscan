"""Choose the ridge settings using validation photos only.

Quick check with one session (saves nothing):
    python tune_ridge.py --quick
Full run, which saves results/validation.json:
    python tune_ridge.py
"""

import argparse
import json
import sys

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import config
import data_utils
import retrieval


def load_data(session_count):
    """Load scaled voxels and embeddings for the first sessions, split by photo."""
    trials = pd.read_csv(config.TRIAL_TABLE_FILE)
    # Keep training rows only. This script must never see the official test rows.
    trials = trials[(trials["split"] == "train") & (trials["session"] <= session_count)]
    train, validation = data_utils.split_train_validation(trials)

    embeddings = np.load(config.EMBEDDINGS_FILE)
    embedding_index = np.load(config.EMBEDDING_INDEX_FILE)
    train_rows = data_utils.find_embedding_rows(train["image_index"], embedding_index)
    validation_images = np.unique(validation["image_index"])
    validation_rows = data_utils.find_embedding_rows(validation_images, embedding_index)

    with h5py.File(config.DATA_DIR / config.VOXEL_FILE) as voxel_file:
        voxels = voxel_file["betas"]
        train_voxels = data_utils.load_voxels(voxels, train["global_trial"])
        validation_voxels = data_utils.load_voxels(voxels, validation["global_trial"])

    # Learn the scaling from training trials, then apply it to both parts.
    scaler = StandardScaler(copy=False)  # copy=False saves over 1 GB of memory
    return {
        "train_voxels": scaler.fit_transform(train_voxels),
        "train_embeddings": embeddings[train_rows],
        "validation_voxels": scaler.transform(validation_voxels),
        "validation_trial_images": validation["image_index"].to_numpy(),
        "validation_embeddings": embeddings[validation_rows],  # one row per photo
    }


def score(predictions, data, centred):
    """Average repeats of each photo, then return the average percentile rank."""
    predictions, _ = data_utils.average_repeats(predictions, data["validation_trial_images"])
    photos = data["validation_embeddings"]
    if centred:
        # Remove what all photos have in common, measured on training photos only.
        common_part = data["train_embeddings"].mean(axis=0)
        predictions = predictions - common_part
        photos = photos - common_part
    return float(retrieval.percentile_ranks(predictions, photos).mean())


def fit_and_predict(data, train_embeddings, alpha):
    """Fit ridge on the training trials and predict the validation trials."""
    model = Ridge(alpha=alpha).fit(data["train_voxels"], train_embeddings)
    return model.predict(data["validation_voxels"])


def try_alpha(data, alpha):
    """Score one alpha, both with and without centring."""
    predictions = fit_and_predict(data, data["train_embeddings"], alpha)
    results = []
    for centred in [False, True]:
        rank = score(predictions, data, centred)
        results.append({"alpha": alpha, "centred": centred, "percentile_rank": rank})
        print(f"  alpha {alpha:<8.0e} centred {centred!s:<5}  {rank:.4f}", flush=True)
    return results


def search_settings(data):
    """Try every alpha, and go further if the best one is at the edge of the grid."""
    alphas = list(config.RIDGE_ALPHAS)
    results = [result for alpha in alphas for result in try_alpha(data, alpha)]
    while True:
        best = max(results, key=lambda result: result["percentile_rank"])
        if best["alpha"] == min(alphas) and best["alpha"] > config.SMALLEST_ALPHA:
            next_alpha = best["alpha"] / 10
        elif best["alpha"] == max(alphas) and best["alpha"] < config.LARGEST_ALPHA:
            next_alpha = best["alpha"] * 10
        else:
            return best, results, best["alpha"] in (min(alphas), max(alphas))
        alphas.append(next_alpha)
        results += try_alpha(data, next_alpha)


def tune(session_count):
    """Choose settings for one session count and compare them with both controls."""
    print(f"\nFirst {session_count} session(s)")
    data = load_data(session_count)
    train_count = len(data["train_embeddings"])
    trial_count = len(data["validation_trial_images"])
    photo_count = len(data["validation_embeddings"])
    print(f"  {train_count} training trials, {photo_count} validation photos")
    best, results, at_edge = search_settings(data)

    mean_predictions = retrieval.predict_mean(data["train_embeddings"], trial_count)
    # Shuffling breaks the link between brain and photo, so this should be near 0.5.
    order = np.random.default_rng(config.SEED).permutation(train_count)
    shuffled = fit_and_predict(data, data["train_embeddings"][order], best["alpha"])
    summary = {
        "sessions": session_count,
        "training_trials": train_count,
        "validation_trials": trial_count,
        "validation_photos": photo_count,
        "chosen": best,
        "chosen_alpha_is_at_edge": at_edge,
        "mean_baseline": score(mean_predictions, data, centred=False),
        "shuffled_control": score(shuffled, data, best["centred"]),
        "all_results": results,
    }
    print(f"  Chosen: alpha {best['alpha']:.0e}, centred {best['centred']}")
    print(f"  Ridge {best['percentile_rank']:.4f}, mean baseline "
          f"{summary['mean_baseline']:.4f}, shuffled {summary['shuffled_control']:.4f}")
    return summary


def main(arguments=None):
    """Tune each session count and save the scores and chosen settings."""
    parser = argparse.ArgumentParser(description="Tune ridge on validation photos.")
    parser.add_argument("--quick", action="store_true", help="one session, saves nothing")
    options = parser.parse_args(arguments)

    print("Average percentile rank on validation photos: 0.5 is chance, 1.0 is perfect.")
    if options.quick:
        tune(1)
        print("\nQUICK MODE: nothing was saved.")
        return 0

    summaries = [tune(session_count) for session_count in config.SESSION_COUNTS]
    report = {
        "note": "Validation scores for choosing settings. These are not test results.",
        "metric": "average percentile rank (0.5 is chance, 1.0 is perfect)",
        "seed": config.SEED,
        "clip_model": config.CLIP_MODEL,
        "clip_weights": config.CLIP_WEIGHTS,
        "session_counts": summaries,
    }
    config.RESULTS_DIR.mkdir(exist_ok=True)
    config.VALIDATION_FILE.write_text(json.dumps(report, indent=2) + "\n", newline="\n")
    print(f"\nSaved {config.VALIDATION_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
