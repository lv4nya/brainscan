"""Check, and only if asked download, the 43 NSD files this project needs.

Dry run (downloads nothing):
    python download_data.py

Real download (only after you have accepted the NSD terms yourself):
    python download_data.py --download --i-have-accepted-the-nsd-terms
"""

import argparse
import shutil
import sys

from huggingface_hub import HfApi, hf_hub_download

import config

CLOUD_FOLDER_NAMES = ("onedrive", "dropbox", "google drive", "icloud")


def format_size(size_in_bytes):
    """Turn a number of bytes into text such as '1.89 GB' (1 GB = 1000 MB)."""
    if size_in_bytes >= 1000**3:
        return f"{size_in_bytes / 1000**3:.2f} GB"
    return f"{size_in_bytes / 1000**2:.1f} MB"


def fetch_file_sizes():
    """Ask Hugging Face for the current size of each required file."""
    # Naming the exact paths means we never list or touch the rest of the repo.
    files = HfApi().get_paths_info(
        config.HF_REPO_ID, config.REQUIRED_FILES, repo_type=config.HF_REPO_TYPE
    )
    return {file.path: file.size for file in files}


def find_missing_online(file_sizes):
    """Return the required files that Hugging Face did not list."""
    return [path for path in config.REQUIRED_FILES if path not in file_sizes]


def is_already_downloaded(path, expected_size):
    """Say whether data/ already holds this file at the expected size."""
    local_file = config.DATA_DIR / path
    return local_file.is_file() and local_file.stat().st_size == expected_size


def get_free_disk_bytes():
    """Return the free space on the disk that holds the project folder."""
    # data/ may not exist yet, so measure the project folder that contains it.
    return shutil.disk_usage(config.PROJECT_DIR).free


def is_in_cloud_folder(folder):
    """Say whether a folder looks like it is synced to a cloud service."""
    return any(name in str(folder).lower() for name in CLOUD_FOLDER_NAMES)


def print_report(file_sizes, files_to_download, free_bytes):
    """Print every file, its size, the total and the free disk space."""
    for path in config.REQUIRED_FILES:
        status = "to download" if path in files_to_download else "already here"
        print(f"{format_size(file_sizes[path]):>10}  {status:<12}  {path}")

    total_bytes = sum(file_sizes[path] for path in config.REQUIRED_FILES)
    remaining_bytes = sum(file_sizes[path] for path in files_to_download)
    print()
    print(f"Files needed:      {len(config.REQUIRED_FILES)}")
    print(f"Total size:        {format_size(total_bytes)}")
    print(f"Still to download: {len(files_to_download)} files, {format_size(remaining_bytes)}")
    print(f"Free disk space:   {format_size(free_bytes)}")


def download_files(files_to_download):
    """Download the listed files into data/, one at a time."""
    for path in files_to_download:
        print(f"Downloading {path}")
        hf_hub_download(
            config.HF_REPO_ID,
            path,
            repo_type=config.HF_REPO_TYPE,
            local_dir=config.DATA_DIR,
        )


def read_arguments(arguments):
    """Read the two safety flags from the command line."""
    parser = argparse.ArgumentParser(description="Check or download the NSD files.")
    parser.add_argument("--download", action="store_true", help="download the files")
    parser.add_argument(
        "--i-have-accepted-the-nsd-terms",
        action="store_true",
        dest="accepted_terms",
        help="confirm that you have personally accepted the NSD terms",
    )
    return parser.parse_args(arguments)


def main(arguments=None):
    """Run the checks in order. Return 0 for success and 1 for a problem."""
    options = read_arguments(arguments)

    if options.download and not options.accepted_terms:
        print("STOPPED: --download also needs --i-have-accepted-the-nsd-terms.")
        print("Read and accept the NSD terms yourself first. See README.md.")
        return 1

    file_sizes = fetch_file_sizes()
    missing_files = find_missing_online(file_sizes)
    if missing_files:
        print("STOPPED: these files were not found on Hugging Face:")
        print("\n".join(missing_files))
        return 1

    files_to_download = [
        path
        for path in config.REQUIRED_FILES
        if not is_already_downloaded(path, file_sizes[path])
    ]
    free_bytes = get_free_disk_bytes()
    print_report(file_sizes, files_to_download, free_bytes)

    if is_in_cloud_folder(config.DATA_DIR):
        print("\nWARNING: data/ is in a cloud-synced folder, so NSD files may be")
        print("uploaded to that service. Move the project somewhere that is not synced.")

    remaining_bytes = sum(file_sizes[path] for path in files_to_download)
    if files_to_download and free_bytes < remaining_bytes + config.SPARE_DISK_BYTES:
        print("\nSTOPPED: not enough free disk space for the download plus")
        print(f"{format_size(config.SPARE_DISK_BYTES)} to spare.")
        return 1

    if not options.download:
        print("\nDRY RUN: nothing was downloaded.")
        return 0

    if not files_to_download:
        print("\nAll files are already here. Nothing to download.")
        return 0

    answer = input("\nType yes to start the download: ")
    if answer.strip().lower() != "yes":
        print("Cancelled. Nothing was downloaded.")
        return 1

    download_files(files_to_download)
    print("\nDownload finished.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
