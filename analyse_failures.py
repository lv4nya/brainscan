"""Study where the final model goes wrong, using its saved test predictions.

This does not change or rescore the model. Run it after final_test.py:
    python analyse_failures.py
"""

import json
import sys

import numpy as np

import config
import retrieval

# Places in the ranking, grouped. The last number in each pair is included.
PLACE_GROUPS = [(1, 1), (2, 5), (6, 10), (11, 50), (51, 100), (101, 300)]


def load_predictions():
    """Load the averaged predictions of the main model, and the photos' embeddings."""
    with np.load(config.TEST_PREDICTIONS_FILE) as saved:
        return {name: saved[name] for name in saved.files}


def rank_photos(saved, draw):
    """Rank one draw. Return similarities, the right photo's place and the chosen photo."""
    similarity = retrieval.find_similarity(saved["predictions"][draw], saved["photos"][draw])
    places = 1 + (similarity > np.diag(similarity)[:, None]).sum(axis=1)
    return similarity, places, similarity.argmax(axis=1)


def group_places(places):
    """Return the share of right photos in each group of places."""
    return [float(np.mean((places >= first) & (places <= last))) for first, last in PLACE_GROUPS]


def find_popular_photos(saved):
    """Count how often each photo is chosen, compared with how often it was a candidate."""
    photo_count = len(saved["photos"])
    chosen, offered, wrongly_chosen = (np.zeros(photo_count) for _ in range(3))
    for draw in saved["draws"]:
        _, places, choices = rank_photos(saved, draw)
        offered[draw] += 1
        np.add.at(chosen, draw[choices], 1)
        np.add.at(wrongly_chosen, draw[choices[places > 1]], 1)
    # Each draw has 300 choices for 300 photos, so a fair average is 1 per draw.
    rate = chosen[offered > 0] / offered[offered > 0]
    most_popular = np.sort(wrongly_chosen)[::-1][: photo_count // 10]
    return {
        "most_choices_per_draw_for_one_photo": float(rate.max()),
        "photos_chosen_over_3_times_per_draw": int(np.sum(rate > 3)),
        "photos_never_chosen": int(np.sum(rate == 0)),
        "photos_offered": int(len(rate)),
        "share_of_wrong_choices_from_top_tenth": float(most_popular.sum() / wrongly_chosen.sum()),
    }


def compare_wrong_choices(saved):
    """Return how similar wrong choices are to the right photo, and random photos too."""
    wrong, random = [], []
    random_generator = np.random.default_rng(config.SEED)
    for draw in saved["draws"]:
        _, places, choices = rank_photos(saved, draw)
        photos = retrieval.scale_to_length_one(saved["photos"][draw])
        mistakes = np.flatnonzero(places > 1)
        # Moving 1 to 299 places along always lands on a different photo.
        others = (mistakes + random_generator.integers(1, len(draw), len(mistakes))) % len(draw)
        wrong.append(np.sum(photos[mistakes] * photos[choices[mistakes]], axis=1))
        random.append(np.sum(photos[mistakes] * photos[others], axis=1))
    return {"wrong_choice": float(np.concatenate(wrong).mean()),
            "random_photo": float(np.concatenate(random).mean())}


def choose_examples(saved):
    """Pick examples from the first draw by fixed rules, so none are hand-picked.

    best: right, with the largest lead over the runner-up
    worst: the right photo had the lowest place
    random: any result, right or wrong
    mistakes: 20 random wrong answers, for sorting into categories
    """
    draw = saved["draws"][0]
    similarity, places, choices = rank_photos(saved, draw)
    top_two = np.sort(similarity, axis=1)[:, -2:]
    lead = np.where(places == 1, top_two[:, 1] - top_two[:, 0], -np.inf)
    random_generator = np.random.default_rng(config.SEED)
    wrong = np.flatnonzero(places > 1)
    groups = {
        "best": np.argsort(-lead)[:10],
        "worst": np.argsort(-places)[:10],
        "random": random_generator.choice(len(draw), min(10, len(draw)), replace=False),
        "mistakes": random_generator.choice(wrong, min(20, len(wrong)), replace=False),
    }
    photo_ids = saved["image_index"][draw]
    return {
        name: [{"right": int(photo_ids[row]), "chosen": int(photo_ids[choices[row]]),
                "place": int(places[row])} for row in rows]
        for name, rows in groups.items()
    }


def main():
    """Summarise the mistakes as totals, which are safe to publish."""
    saved = load_predictions()
    places = np.concatenate([rank_photos(saved, draw)[1] for draw in saved["draws"]])
    sizes = [last - first + 1 for first, last in PLACE_GROUPS]
    summary = {
        "note": "Official test photos, 40 sessions, repeats averaged, all 30 draws of 300.",
        "top1": float(np.mean(places == 1)),
        "median_place": float(np.median(places)),
        "place_groups": PLACE_GROUPS,
        "share_in_group": group_places(places),
        "share_in_group_if_guessing": [size / config.CANDIDATE_COUNT for size in sizes],
        "popular_photos": find_popular_photos(saved),
        "similarity_to_right_photo": compare_wrong_choices(saved),
    }
    config.FAILURE_SUMMARY_FILE.write_text(json.dumps(summary, indent=2) + "\n", newline="\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
