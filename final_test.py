"""Score the frozen settings on the official test photos. Run this once.

Practise first. This uses validation photos in place of the test photos:
    python final_test.py --rehearsal
The real test, which saves results/test_results.json:
    python final_test.py
"""

import argparse
import json
import subprocess
import sys

import h5py
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

import config
import data_utils
import retrieval


def run_git(*arguments):
    """Run a Git command in the project folder and return what it prints."""
    result = subprocess.run(
        ["git", *arguments], cwd=config.PROJECT_DIR, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def find_commit():
    """Return the current Git commit. Stop if the code or settings are not in it."""
    frozen = ["*.py", "requirements.txt", "results/validation.json"]
    if not run_git("ls-files", "results/validation.json"):
        raise ValueError("commit results/validation.json before the test")
    if run_git("status", "--porcelain", "--", *frozen):
        raise ValueError("commit every change to the code and settings before the test")
    return run_git("rev-parse", "HEAD")


def load_settings():
    """Load the settings that were chosen on validation photos."""
    report = json.loads(config.VALIDATION_FILE.read_text())
    if (report["clip_model"], report["clip_weights"]) != (config.CLIP_MODEL, config.CLIP_WEIGHTS):
        raise ValueError("the settings were chosen with a different CLIP model")
    return {item["sessions"]: item["chosen"] for item in report["session_counts"]}


def split_trials(rehearsal):
    """Return training and test trials, after checking them for leakage."""
    trials = pd.read_csv(config.TRIAL_TABLE_FILE).sort_values("global_trial")
    train, test = trials[trials["split"] == "train"], trials[trials["split"] == "test"]
    smaller_train, validation = data_utils.split_train_validation(train)
    data_utils.check_no_leakage(smaller_train, validation, test)
    print("Leakage: all six checks passed.")
    return (smaller_train, validation) if rehearsal else (train, test)


def score_sessions(voxels, train, test, embeddings, index, setting, draws):
    """Fit one session count. Return its 30 draw scores for each condition."""
    photo_ids = np.unique(test["image_index"])
    targets = embeddings[data_utils.find_embedding_rows(train["image_index"], index)]
    photos = embeddings[data_utils.find_embedding_rows(photo_ids, index)]
    scaler = StandardScaler(copy=False)
    train_voxels = scaler.fit_transform(data_utils.load_voxels(voxels, train["global_trial"]))
    test_voxels = scaler.transform(data_utils.load_voxels(voxels, test["global_trial"]))
    common_part = targets.mean(axis=0) if setting["centred"] else 0

    def predict(train_targets):
        model = Ridge(alpha=setting["alpha"]).fit(train_voxels, train_targets)
        return model.predict(test_voxels) - common_part

    def average(predictions):
        return data_utils.average_repeats(predictions, test["image_index"])[0]

    ridge = predict(targets)
    order = np.random.default_rng(config.SEED).permutation(len(targets))
    # Trials are in time order, so the first row of each photo is its first viewing.
    # np.unique also sorts by photo, which matches the order of photo_ids.
    first_viewing = np.unique(test["image_index"], return_index=True)[1]
    mean_baseline = retrieval.predict_mean(targets, len(photos))
    averaged = average(ridge)

    def score(predictions, candidates):
        return retrieval.top1_for_each_draw(predictions, candidates, draws).tolist()

    draw_scores = {
        "mean_baseline": score(mean_baseline, photos),  # never centred: it would be zero
        "ridge_shuffled": score(average(predict(targets[order])), photos - common_part),
        "ridge_averaged": score(averaged, photos - common_part),
        "ridge_single_trial": score(ridge[first_viewing], photos - common_part),
    }
    return draw_scores, {"predictions": averaged, "photos": photos - common_part,
                         "image_index": photo_ids}


def main(arguments=None):
    """Check everything, score every session count, then save and print the results."""
    parser = argparse.ArgumentParser(description="Run the one-time final test.")
    parser.add_argument("--rehearsal", action="store_true", help="use validation photos")
    rehearsal = parser.parse_args(arguments).rehearsal

    if not rehearsal and config.TEST_RESULTS_FILE.exists():
        print("STOPPED: the test has already been run. See results/test_results.json.")
        print("If a bug forces a rerun, move that file away and explain why in README.md.")
        return 1
    commit = None if rehearsal else find_commit()
    settings = load_settings()
    train, test = split_trials(rehearsal)
    embeddings = np.load(config.EMBEDDINGS_FILE)
    index = np.load(config.EMBEDDING_INDEX_FILE)
    # Chosen once, so every model is scored on exactly the same sets of photos.
    draws = retrieval.make_draws(test["image_index"].nunique())

    results = []
    with h5py.File(config.DATA_DIR / config.VOXEL_FILE) as voxel_file:
        for sessions, setting in settings.items():
            part = train[train["session"] <= sessions]
            print(f"Fitting {sessions} session(s), {len(part)} training trials...", flush=True)
            draw_scores, details = score_sessions(
                voxel_file["betas"], part, test, embeddings, index, setting, draws
            )
            results.append({"sessions": sessions, "training_trials": len(part),
                            "training_photos": int(part["image_index"].nunique()),
                            "alpha": setting["alpha"], "centred": setting["centred"],
                            "draw_scores": draw_scores})

    report = {
        "note": "subj01 only, on photos held out from training. Not an unseen person.",
        "metric": "top-1 image retrieval, brain to image",
        "git_commit": commit,
        "seed": config.SEED,
        "draws": config.DRAW_COUNT,
        "candidates": config.CANDIDATE_COUNT,
        "chance": 1 / config.CANDIDATE_COUNT,
        "clip_model": config.CLIP_MODEL,
        "clip_weights": config.CLIP_WEIGHTS,
        "scikit_learn_version": sklearn.__version__,
        "test_trials": len(test),
        "test_photos": int(test["image_index"].nunique()),
        "session_counts": results,
    }
    if not rehearsal:
        config.TEST_RESULTS_FILE.write_text(json.dumps(report, indent=2) + "\n", newline="\n")
        # The last session count is the main model. Milestone 7 studies its mistakes.
        np.savez(config.TEST_PREDICTIONS_FILE, draws=draws, **details)

    print("\nREHEARSAL on validation photos" if rehearsal else "\nFINAL TEST")
    print("Average top-1 out of 300, and the spread over 30 draws")
    for item in results:
        print(f"\n{item['sessions']} session(s)")
        for name, scores in item["draw_scores"].items():
            print(f"  {name:<20} {np.mean(scores):7.2%}  +/- {np.std(scores, ddof=1):.2%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
