"""Turn every photo subj01 saw into a frozen CLIP embedding.

Run this after inspect_data.py. The first run downloads the CLIP weights (605 MB):
    python make_embeddings.py
To use the larger CLIP model instead (1.7 GB, and hours on a CPU):
    python make_embeddings.py --large
If the computer stops partway, run the same command again to continue.
"""

import argparse
import json
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np
import open_clip
import pandas as pd
import torch

import config


def load_clip():
    """Load the pretrained CLIP model, ready for use but not for training."""
    model = open_clip.create_model(
        config.CLIP_MODEL,
        pretrained=config.CLIP_WEIGHTS,
        # Stop if the weights are unavailable, instead of using a random model.
        require_pretrained=True,
    )
    return model.eval()


def prepare_photos(photos, model):
    """Convert stored photos into the numbers that this CLIP model expects."""
    # The stored values already run from 0 to 1. If that were wrong, the
    # normalisation below would be wrong too, so check instead of assuming.
    if photos.min() < 0 or photos.max() > 1:
        raise ValueError("photo values should be between 0 and 1")
    photos = torch.from_numpy(photos.astype(np.float32))
    mean = torch.tensor(model.visual.image_mean).view(1, 3, 1, 1)
    spread = torch.tensor(model.visual.image_std).view(1, 3, 1, 1)
    return (photos - mean) / spread


def embed_photos(photos, model):
    """Return one embedding of length 1 for each photo in the batch."""
    # inference_mode turns off everything needed for training. CLIP stays frozen.
    with torch.inference_mode():
        embeddings = model.encode_image(prepare_photos(photos, model))
        embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
    return embeddings.numpy()


def use_large_clip():
    """Switch every CLIP setting to the larger model for this run."""
    for name in ["CLIP_MODEL", "CLIP_WEIGHTS", "EMBEDDINGS_FILE", "EMBEDDING_INDEX_FILE",
                 "EMBEDDING_INFO_FILE", "NEIGHBOUR_PREVIEW_FILE"]:
        setattr(config, name, getattr(config, f"LARGE_{name}"))


def embed_all(images, image_indexes, model, partial_file=None):
    """Embed the chosen rows of the image file in small batches.

    With a partial_file, progress is saved there and an interrupted run continues.
    """
    batches = []
    if partial_file is not None and partial_file.exists():
        batches.append(np.load(partial_file))
        print(f"  Continuing after {len(batches[0])} photos")
    first = sum(len(batch) for batch in batches)
    for start in range(first, len(image_indexes), config.CLIP_BATCH_SIZE):
        # h5py needs sorted row numbers without repeats. image_indexes has both.
        rows = image_indexes[start : start + config.CLIP_BATCH_SIZE]
        batches.append(embed_photos(images[rows], model))
        done = start + len(rows)
        if len(batches) % 10 == 0 or done == len(image_indexes):
            print(f"  {done} of {len(image_indexes)} photos", flush=True)
            if partial_file is not None:
                # Write a second file, then swap it in, so that stopping halfway
                # through the save cannot damage the progress so far.
                new_file = partial_file.with_suffix(".new.npy")
                np.save(new_file, np.concatenate(batches))
                new_file.replace(partial_file)
    return np.concatenate(batches)


def check_embeddings(embeddings, image_indexes, images, model):
    """Stop if a row is missing, has the wrong length or belongs to another photo."""
    if len(embeddings) != len(image_indexes):
        raise ValueError("there should be one embedding for each photo")
    if not np.isfinite(embeddings).all():
        raise ValueError("an embedding has missing or infinite values")
    if not np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-4):
        raise ValueError("an embedding does not have length 1")

    # Embed a few photos again, one at a time. A match shows that batching did not
    # change the result and that each row still belongs to its image_index.
    random_generator = np.random.default_rng(config.SEED)
    sample_size = min(5, len(image_indexes))
    largest_difference = 0
    for row in random_generator.choice(len(image_indexes), sample_size, replace=False):
        photo = images[[image_indexes[row]]]
        difference = np.abs(embed_photos(photo, model)[0] - embeddings[row]).max()
        largest_difference = max(largest_difference, difference)
    if largest_difference > 1e-3:
        raise ValueError("a photo embedded alone does not match its saved row")
    return largest_difference


def find_neighbours(embeddings, row, count):
    """Return the rows of the most similar photos, most similar first."""
    similarity = embeddings @ embeddings[row]
    similarity[row] = -np.inf  # a photo is always most similar to itself
    return np.argsort(-similarity)[:count]


def save_neighbour_preview(embeddings, image_indexes, images):
    """Save a picture of 5 random photos, each beside its 4 nearest neighbours."""
    random_generator = np.random.default_rng(config.SEED)
    figure, axes = plt.subplots(5, 5, figsize=(11, 11))
    for axis_row in axes:
        query = random_generator.integers(len(image_indexes))
        neighbours = find_neighbours(embeddings, query, count=4)
        for axis, row in zip(axis_row, [query, *neighbours]):
            photo = images[image_indexes[row]].astype(np.float32)
            axis.imshow(np.moveaxis(photo, 0, -1))
            similarity = embeddings[query] @ embeddings[row]
            axis.set_title("chosen photo" if row == query else f"similarity {similarity:.2f}")
            axis.axis("off")
    figure.tight_layout()
    figure.savefig(config.NEIGHBOUR_PREVIEW_FILE)
    plt.close(figure)


def main(arguments=None):
    """Embed each unique photo once, check the result and save it."""
    parser = argparse.ArgumentParser(description="Make CLIP embeddings.")
    parser.add_argument("--large", action="store_true", help="use the larger CLIP model")
    if parser.parse_args(arguments).large:
        use_large_clip()

    trials = pd.read_csv(config.TRIAL_TABLE_FILE)
    image_indexes = np.unique(trials["image_index"])  # sorted, without repeats
    print(f"Embedding {len(image_indexes)} photos with {config.CLIP_MODEL}...")
    model = load_clip()

    with h5py.File(config.DATA_DIR / config.IMAGE_FILE) as image_file:
        images = image_file["images"]
        partial_file = config.EMBEDDINGS_FILE.with_suffix(".partial.npy")
        embeddings = embed_all(images, image_indexes, model, partial_file)
        difference = check_embeddings(embeddings, image_indexes, images, model)

        # Preview training photos only, so the test photos stay unseen.
        train_images = trials.loc[trials["split"] == "train", "image_index"]
        is_train = np.isin(image_indexes, train_images)
        save_neighbour_preview(embeddings[is_train], image_indexes[is_train], images)

    np.save(config.EMBEDDINGS_FILE, embeddings)
    np.save(config.EMBEDDING_INDEX_FILE, image_indexes)
    info = {
        "model": config.CLIP_MODEL,
        "weights": config.CLIP_WEIGHTS,
        "photos": len(image_indexes),
        "numbers_per_embedding": embeddings.shape[1],
        "open_clip_version": open_clip.__version__,
        "torch_version": torch.__version__,
    }
    config.EMBEDDING_INFO_FILE.write_text(json.dumps(info, indent=2))
    partial_file.unlink()  # finished, so the saved progress is no longer needed

    print(f"\nEmbeddings: {embeddings.shape}, {embeddings.dtype}, all of length 1")
    print(f"Alone versus in a batch: largest difference {difference:.1e}")
    print(f"Saved to {config.OUTPUTS_DIR}")
    print(f"Now look at {config.NEIGHBOUR_PREVIEW_FILE.name}: do the neighbours make sense?")
    return 0


if __name__ == "__main__":
    sys.exit(main())
