"""Tests for the embedding script, using a tiny fake model and made-up photos."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

# Let the tests import the scripts in the folder above this one.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
import make_embeddings


class FakeClip:
    """Stand-in for CLIP: an embedding is the average of each colour, plus 1."""

    visual = SimpleNamespace(image_mean=(0.5, 0.4, 0.3), image_std=(0.2, 0.2, 0.1))

    def encode_image(self, photos):
        return photos.mean(dim=(2, 3)) + 1


@pytest.fixture
def photos():
    """100 random photos. The axis order matches the real file."""
    return np.random.default_rng(0).random((100, 3, 8, 8)).astype(np.float16)


def test_photos_are_normalised_exactly_once():
    photo = np.full((1, 3, 2, 2), 0.5, dtype=np.float16)
    prepared = make_embeddings.prepare_photos(photo, FakeClip())
    assert prepared.dtype == torch.float32
    np.testing.assert_allclose(prepared[0, :, 0, 0], [0.0, 0.5, 2.0], atol=1e-5)


@pytest.mark.parametrize("bad_value", [-0.5, 255])
def test_unexpected_pixel_values_stop_the_script(bad_value):
    photo = np.full((1, 3, 2, 2), bad_value, dtype=np.float32)
    with pytest.raises(ValueError, match="between 0 and 1"):
        make_embeddings.prepare_photos(photo, FakeClip())


def test_rows_follow_image_indexes_across_batches(photos, monkeypatch):
    monkeypatch.setattr(config, "CLIP_BATCH_SIZE", 4)
    image_indexes = np.array([2, 3, 5, 7, 11, 13, 17, 90, 99])
    embeddings = make_embeddings.embed_all(photos, image_indexes, FakeClip())
    assert embeddings.shape == (9, 3)
    np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-6)
    for row, image_index in enumerate(image_indexes):
        alone = make_embeddings.embed_photos(photos[[image_index]], FakeClip())[0]
        np.testing.assert_allclose(embeddings[row], alone, atol=1e-6)


def test_checks_accept_good_and_reject_bad_embeddings(photos):
    image_indexes = np.arange(0, 100, 5)
    model = FakeClip()
    good = make_embeddings.embed_all(photos, image_indexes, model)
    make_embeddings.check_embeddings(good, image_indexes, photos, model)

    missing = good.copy()
    missing[0, 0] = np.nan
    bad_examples = [
        (good[:-1], "one embedding for each photo"),
        (missing, "missing or infinite"),
        (good * 2, "length 1"),
        (np.roll(good, 1, axis=0), "does not match its saved row"),
    ]
    for bad, message in bad_examples:
        with pytest.raises(ValueError, match=message):
            make_embeddings.check_embeddings(bad, image_indexes, photos, model)


def test_nearest_neighbours_are_ordered_and_leave_out_the_photo_itself():
    embeddings = np.array([[1, 0], [0, 1], [0.8, 0.6], [0.6, 0.8]])
    assert make_embeddings.find_neighbours(embeddings, 0, count=2).tolist() == [2, 3]


def test_whole_script_saves_matching_files(photos, monkeypatch, tmp_path):
    for name in ["TRIAL_TABLE_FILE", "EMBEDDINGS_FILE", "EMBEDDING_INDEX_FILE",
                 "EMBEDDING_INFO_FILE", "NEIGHBOUR_PREVIEW_FILE"]:
        monkeypatch.setattr(config, name, tmp_path / getattr(config, name).name)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(make_embeddings, "load_clip", FakeClip)
    with h5py.File(tmp_path / config.IMAGE_FILE, "w") as image_file:
        image_file["images"] = photos
    # Repeated and unsorted on purpose, like the real trial table.
    pd.DataFrame({"split": ["train"] * 8 + ["test"],
                  "image_index": [40, 3, 40, 8, 3, 21, 60, 77, 50]}
                 ).to_csv(config.TRIAL_TABLE_FILE, index=False)

    assert make_embeddings.main([]) == 0
    assert np.load(config.EMBEDDING_INDEX_FILE).tolist() == [3, 8, 21, 40, 50, 60, 77]
    assert np.load(config.EMBEDDINGS_FILE).shape == (7, 3)
    assert json.loads(config.EMBEDDING_INFO_FILE.read_text())["photos"] == 7
    assert config.NEIGHBOUR_PREVIEW_FILE.exists()
    assert not list(tmp_path.glob("*partial*"))


def test_interrupted_run_continues_and_gives_the_same_result(photos, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CLIP_BATCH_SIZE", 4)
    image_indexes = np.arange(0, 100, 2)
    partial_file = tmp_path / "embeddings.partial.npy"
    complete = make_embeddings.embed_all(photos, image_indexes, FakeClip())

    class InterruptedClip(FakeClip):
        calls = 0

        def encode_image(self, batch):
            self.calls += 1
            if self.calls > 11:
                raise KeyboardInterrupt
            return super().encode_image(batch)

    with pytest.raises(KeyboardInterrupt):
        make_embeddings.embed_all(photos, image_indexes, InterruptedClip(), partial_file)
    assert len(np.load(partial_file)) == 40  # the last save came after 10 batches

    continued = make_embeddings.embed_all(photos, image_indexes, FakeClip(), partial_file)
    np.testing.assert_allclose(continued, complete)


def test_large_option_uses_its_own_model_and_files(monkeypatch):
    names = ["CLIP_MODEL", "CLIP_WEIGHTS", "EMBEDDINGS_FILE", "EMBEDDING_INDEX_FILE",
             "EMBEDDING_INFO_FILE", "NEIGHBOUR_PREVIEW_FILE"]
    before = {name: getattr(config, name) for name in names}
    for name in names:
        monkeypatch.setattr(config, name, before[name])  # restores it afterwards
    make_embeddings.use_large_clip()
    assert config.CLIP_MODEL == "ViT-L-14"
    for name in names:
        assert getattr(config, name) != before[name]
