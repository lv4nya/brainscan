"""Tests for the downloader. They use made-up sizes, no network and no NSD data."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# Let the tests import the scripts in the folder above this one.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
import download_data

BOTH_FLAGS = ["--download", "--i-have-accepted-the-nsd-terms"]
FAKE_SIZE = 1000
PLENTY_OF_SPACE = 100 * 1000**3


@pytest.fixture
def fake_world(monkeypatch, tmp_path):
    """Replace Hugging Face, the disk and the keyboard with safe stand-ins."""
    world = SimpleNamespace(
        sizes={path: FAKE_SIZE for path in config.REQUIRED_FILES},
        free_bytes=PLENTY_OF_SPACE,
        answer="yes",
        metadata_requests=[],
        downloads=[],
    )

    class FakeHfApi:
        def get_paths_info(self, repo_id, paths, *, repo_type):
            world.metadata_requests.append((repo_id, list(paths), repo_type))
            return [
                SimpleNamespace(path=path, size=world.sizes[path])
                for path in paths
                if path in world.sizes
            ]

    def fake_download(repo_id, path, *, repo_type, local_dir):
        world.downloads.append((repo_id, path, repo_type, local_dir))

    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(download_data, "HfApi", FakeHfApi)
    monkeypatch.setattr(download_data, "hf_hub_download", fake_download)
    monkeypatch.setattr(download_data, "get_free_disk_bytes", lambda: world.free_bytes)
    monkeypatch.setattr("builtins.input", lambda prompt: world.answer)
    return world


def test_file_list_is_exactly_the_43_files_in_the_prd():
    expected = {
        "betas_all_subj01_fp32_renorm.hdf5",
        "coco_images_224_float16.hdf5",
        "wds/subj01/new_test/0.tar",
    }
    expected.update(f"wds/subj01/train/{number}.tar" for number in range(40))
    assert len(config.REQUIRED_FILES) == 43
    assert set(config.REQUIRED_FILES) == expected


def test_file_list_has_no_forbidden_files():
    for path in config.REQUIRED_FILES:
        assert "/test/" not in path  # "/new_test/" does not contain "/test/"
        assert "train_logs" not in path
        if "subj" in path:
            assert "subj01" in path


def test_no_flags_prints_a_report_and_downloads_nothing(fake_world, capsys):
    assert download_data.main([]) == 0
    printed = capsys.readouterr().out
    for path in config.REQUIRED_FILES:
        assert path in printed
    assert "Files needed:      43" in printed
    assert "Total size:" in printed
    assert "Free disk space:   100.00 GB" in printed
    assert "DRY RUN" in printed
    assert fake_world.downloads == []


def test_metadata_request_uses_the_dataset_repo_and_only_our_files(fake_world):
    download_data.main([])
    assert fake_world.metadata_requests == [
        ("pscotti/mindeyev2", config.REQUIRED_FILES, "dataset")
    ]


def test_download_flag_alone_is_refused_before_any_request(fake_world, capsys):
    assert download_data.main(["--download"]) == 1
    assert "STOPPED" in capsys.readouterr().out
    assert fake_world.metadata_requests == []
    assert fake_world.downloads == []


def test_terms_flag_alone_is_still_a_dry_run(fake_world):
    assert download_data.main(["--i-have-accepted-the-nsd-terms"]) == 0
    assert fake_world.downloads == []


def test_both_flags_and_yes_request_exactly_our_files(fake_world):
    assert download_data.main(BOTH_FLAGS) == 0
    assert fake_world.downloads == [
        ("pscotti/mindeyev2", path, "dataset", config.DATA_DIR)
        for path in config.REQUIRED_FILES
    ]


def test_any_answer_except_yes_cancels(fake_world):
    fake_world.answer = ""
    assert download_data.main(BOTH_FLAGS) == 1
    assert fake_world.downloads == []


def test_missing_online_file_stops_the_script(fake_world, capsys):
    del fake_world.sizes["wds/subj01/train/7.tar"]
    assert download_data.main(BOTH_FLAGS) == 1
    printed = capsys.readouterr().out
    assert "STOPPED" in printed
    assert "wds/subj01/train/7.tar" in printed
    assert fake_world.downloads == []


@pytest.mark.parametrize("flags", [[], BOTH_FLAGS])
def test_low_disk_space_stops_the_script(fake_world, capsys, flags):
    needed = 43 * FAKE_SIZE + config.SPARE_DISK_BYTES
    fake_world.free_bytes = needed - 1
    assert download_data.main(flags) == 1
    assert "not enough free disk space" in capsys.readouterr().out
    assert fake_world.downloads == []


def test_exactly_enough_disk_space_is_accepted(fake_world):
    fake_world.free_bytes = 43 * FAKE_SIZE + config.SPARE_DISK_BYTES
    assert download_data.main(BOTH_FLAGS) == 0


def test_only_absent_or_incomplete_files_are_downloaded(fake_world):
    """A complete local file is skipped; one with the wrong size is not."""
    for path, size in [("wds/subj01/train/0.tar", FAKE_SIZE),
                       ("wds/subj01/train/1.tar", FAKE_SIZE - 1)]:
        local_file = config.DATA_DIR / path
        local_file.parent.mkdir(parents=True, exist_ok=True)
        local_file.write_bytes(b"x" * size)

    download_data.main(BOTH_FLAGS)
    downloaded = [path for _, path, _, _ in fake_world.downloads]
    assert "wds/subj01/train/0.tar" not in downloaded
    assert "wds/subj01/train/1.tar" in downloaded
    assert len(downloaded) == 42


def test_cloud_synced_folder_gives_a_warning(fake_world, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "OneDrive" / "data")
    download_data.main([])
    assert "cloud-synced" in capsys.readouterr().out
