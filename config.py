"""Settings shared by every script: paths, the random seed and the file list."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"  # downloads, ignored by Git
OUTPUTS_DIR = PROJECT_DIR / "outputs"  # generated files, ignored by Git

SEED = 42

# This is a *dataset* repository, so Hugging Face calls need repo_type="dataset".
HF_REPO_ID = "pscotti/mindeyev2"
HF_REPO_TYPE = "dataset"

VOXEL_FILE = "betas_all_subj01_fp32_renorm.hdf5"
IMAGE_FILE = "coco_images_224_float16.hdf5"

# One file per scanning session: 0.tar is session 1 and 39.tar is session 40.
TRAIN_FILES = [f"wds/subj01/train/{number}.tar" for number in range(40)]

# "new_test" is the current official test set. The folder called "test" belongs
# to an older NSD release and must not be used.
TEST_FILE = "wds/subj01/new_test/0.tar"

REQUIRED_FILES = [VOXEL_FILE, IMAGE_FILE, *TRAIN_FILES, TEST_FILE]

# Space to leave free after a download, so that the disk is never filled up.
SPARE_DISK_BYTES = 5 * 1000**3

# What the data should look like (PRD section 5). If the real data disagrees,
# investigate. Do not edit these numbers to make a check pass.
EXPECTED_VOXEL_SHAPE = (30000, 15724)  # trials, voxels
EXPECTED_IMAGE_SHAPE = (73000, 3, 224, 224)  # images, colour channels, height, width
EXPECTED_TRAIN_TRIALS = 27000
EXPECTED_TRAIN_IMAGES = 9000
EXPECTED_TEST_TRIALS = 3000
EXPECTED_TEST_IMAGES = 1000
TRIALS_PER_SESSION = 750

VALIDATION_SHARE = 0.1  # share of the unique training images

TRIAL_TABLE_FILE = OUTPUTS_DIR / "trials.csv"

# Frozen CLIP model that turns each photo into 512 numbers (PRD section 7.1).
CLIP_MODEL = "ViT-B-32"
CLIP_WEIGHTS = "laion2b_s34b_b79k"
CLIP_BATCH_SIZE = 64

EMBEDDINGS_FILE = OUTPUTS_DIR / "clip_embeddings.npy"
EMBEDDING_INDEX_FILE = OUTPUTS_DIR / "clip_image_indices.npy"
EMBEDDING_INFO_FILE = OUTPUTS_DIR / "clip_embeddings.json"
NEIGHBOUR_PREVIEW_FILE = OUTPUTS_DIR / "neighbour_preview.png"

# Retrieval test (PRD section 8): 30 random draws of 300 photos each.
DRAW_COUNT = 30
CANDIDATE_COUNT = 300

# Ridge regression (PRD sections 7.3 and 8.5). Settings are chosen on validation
# photos only, separately for each number of training sessions.
RIDGE_ALPHAS = [1e2, 1e3, 1e4, 1e5, 1e6]
SMALLEST_ALPHA = 1e-2  # never extend the search beyond these two values
LARGEST_ALPHA = 1e10
SESSION_COUNTS = [1, 2, 5, 10, 20, 40]

RESULTS_DIR = PROJECT_DIR / "results"  # summary numbers only, safe to commit
VALIDATION_FILE = RESULTS_DIR / "validation.json"

# A larger CLIP model, tested as a possible replacement. Its files have their own
# names, so the current embeddings are never overwritten.
LARGE_CLIP_MODEL = "ViT-L-14"
LARGE_CLIP_WEIGHTS = "laion2b_s32b_b82k"
LARGE_EMBEDDINGS_FILE = OUTPUTS_DIR / "large_clip_embeddings.npy"
LARGE_EMBEDDING_INDEX_FILE = OUTPUTS_DIR / "large_clip_image_indices.npy"
LARGE_EMBEDDING_INFO_FILE = OUTPUTS_DIR / "large_clip_embeddings.json"
LARGE_NEIGHBOUR_PREVIEW_FILE = OUTPUTS_DIR / "large_neighbour_preview.png"

# The one-time test on the official test photos (PRD sections 8.3 and 8.5).
TEST_RESULTS_FILE = RESULTS_DIR / "test_results.json"  # summary numbers only
RESULTS_TABLE_FILE = RESULTS_DIR / "results_table.md"
TEST_PREDICTIONS_FILE = OUTPUTS_DIR / "test_predictions.npz"  # private, never commit
FIGURES_DIR = PROJECT_DIR / "site" / "figures"
SESSIONS_FIGURE_FILE = FIGURES_DIR / "sessions_vs_accuracy.svg"

# Failure analysis (PRD Milestone 7). The summary holds totals only, never photo numbers.
FAILURE_SUMMARY_FILE = RESULTS_DIR / "failure_summary.json"
FAILURE_CATEGORIES_FILE = RESULTS_DIR / "failure_categories.json"
RANK_FIGURE_FILE = FIGURES_DIR / "rank_histogram.svg"
