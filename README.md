# Image Retrieval from fMRI Using NSD

When someone looks at a photo in an MRI scanner, the scanner records a pattern of
brain activity. This project asks: given only that pattern, can a simple model
pick the right photo out of 300 candidates?

Each photo is turned into numbers with a frozen, pretrained CLIP model. A ridge
regression then learns to predict those numbers from brain activity.
Guessing at random would be right 1 time in 300, about 0.33%.

The project uses one participant, `subj01`. The model is tested on images
`subj01` saw that were held out from training. It is not tested on other people.

## Results

On official test photos that were held out from training, the model picked the exact
photo out of 300 about 47% of the time, after averaging three viewings of each photo.

Trained on 40 sessions (27,000 trials).

| Model | Top-1 out of 300 | Spread over 30 draws |
|---|---|---|
| Chance | 0.33% | |
| Mean baseline | 0.33% | ± 0.00 |
| Ridge, shuffled control | 0.34% | ± 0.28 |
| **Ridge, repeats averaged** | 46.74% | ± 2.04 |
| Ridge, single trials | 32.74% | ± 2.35 |

The spread shows how much the score depends on which 300 photos are drawn. It does not
show how results would vary between people.

![Accuracy rises with more training sessions, from 15% with one session to 47% with 40](site/figures/sessions_vs_accuracy.svg)

The test was run once, with the settings already committed. The score is 4 to 5 points
below what the same settings reached on validation photos (51.6% on average over four
splits). Part of that gap may be chance, and the rest is unexplained.

## Where it fails

Most mistakes are near misses. The right photo is in the model's top 5 about 80% of the
time.

![The right photo came first 47% of the time and in places 2 to 5 another 33%](site/figures/rank_histogram.svg)

Twenty random mistakes were sorted by eye. In 12 of them, the chosen photo had the same
type of scene (8) or the same main object (4). Another 6 shared only layout or colours,
and 2 had no clear link. This is a small sample, sorted by one person who had seen
suggested labels for the first four.

The model also chooses some photos far too often: one tenth of the test photos received
57% of the wrong choices. The reason was not tested.

**Status:** Milestones 1 to 7 are finished. The project website comes next.

## Setup

You need Python 3.11 or newer. In Windows PowerShell, from this folder:

```powershell
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

On macOS or Linux, use `python3 -m venv .venv` and `.venv/bin/python` instead.

Keep this folder **outside** OneDrive, Dropbox and similar services. They would
copy the NSD files to their own servers.

## Getting access to NSD

1. Read the [NSD Terms and Conditions](https://cvnlab.slite.page/p/IB6BSeW_7o/Terms-and-Conditions).
2. Complete the NSD Data Access Agreement linked from the
   [NSD home page](https://www.naturalscenesdataset.org/). Do this yourself: a
   script or a coding assistant must not do it for you.
3. Keep a private record of the date and the terms, outside this repository.

Being able to download a file does not replace the agreement.

## Checking and downloading the data

This dry run prints the 43 files, their current sizes, which ones you already
have, and your free disk space. It downloads nothing:

```powershell
.venv\Scripts\python download_data.py
```

After you have accepted the NSD terms, this command downloads the files you do not
have yet. It asks you to type `yes` before it starts:

```powershell
.venv\Scripts\python download_data.py --download --i-have-accepted-the-nsd-terms
```

The files are about 24.3 GB in total and go into `data/`, which Git ignores. "Already
here" means the file exists with the right size. It does not check the contents.

Never commit NSD data, images or anything derived from individual trials.

## Checking the data

This reads the downloaded files, prints the real counts beside the expected ones,
runs the leakage checks and saves `outputs/trials.csv`:

```powershell
.venv\Scripts\python inspect_data.py
```

To see some of the photos on your own computer, open the notebook. Clear its outputs
before you commit it, because they contain NSD photos:

```powershell
.venv\Scripts\python -m jupyter lab notebooks/01_explore_data.ipynb
```

### How leakage is prevented

`subj01` saw each photo three times. Splitting by trial would put the same photo in
both training and test data, so the split is by photo. The test set is the official
`new_test` file, and validation is 10% of the unique training photos.

### A limitation of the provided voxel file

The MindEye2 authors had already normalised the voxel values. Measured on the file,
each voxel has a mean of 0 and a standard deviation of 1 over the 27,000 training
trials together, but not over the test trials. This suggests that test trials were not
used for that step. It should not affect our scores, because we rescale every voxel
again using only our own training trials, which cancels it out. We cannot check any
processing that came before it, such as how the voxels were chosen.

## Making the CLIP embeddings

This gives each photo 512 numbers that describe its content, using a pretrained CLIP
model (OpenCLIP `ViT-B-32` with `laion2b_s34b_b79k` weights). CLIP is frozen, which
means that it is never trained here. No GPU is needed:

```powershell
.venv\Scripts\python make_embeddings.py
```

The first run downloads the CLIP weights, about 605 MB. Your photos stay on your
computer. The results go into `outputs/`, along with `neighbour_preview.png`, which
shows some photos beside the ones CLIP finds most similar. Do not share that picture,
because it contains NSD photos.

## Scoring

The main score is **top-1 retrieval**: for each brain response, is the right photo
the most similar of 300 candidates? It is repeated for 30 fixed random draws. The code
is in `retrieval.py`.

This command scores the mean baseline on validation photos. The baseline ignores the
brain and always predicts the average training embedding, so it should score chance:

```powershell
.venv\Scripts\python retrieval.py
```

It reports the **percentile rank**, the share of wrong photos ranked below the right
one. 0.5 is chance and 1.0 is perfect.

## Choosing the ridge settings

Ridge regression learns to predict a photo's CLIP embedding from the brain response.
Two settings are chosen on validation photos, separately for the first 1, 2, 5, 10, 20
and 40 sessions:

- `alpha`, which controls how strongly the model is kept simple.
- Centring, which means subtracting the average training embedding before comparing.

Each choice is compared with the mean baseline and with a shuffled control, where the
link between brain responses and photos is broken on purpose. Start with the quick
check on one session:

```powershell
.venv\Scripts\python tune_ridge.py --quick
.venv\Scripts\python tune_ridge.py
```

The full run saves `results/validation.json`. These scores were used to choose
settings, so they are not the project's results. The test photos are not used here.

## Checking for leakage

This looks for reasons to distrust the validation score. It repeats the scoring with
separately written code, looks for near-copies of training photos, misaligns the brain
data on purpose and tries new validation photos. Run `tune_ridge.py` first:

```powershell
.venv\Scripts\python check_leakage.py
```

## Ideas that did not help

Each was tested on four validation splits. The rule was set in advance: keep a change
only if top-1 improves in every split, and by at least 1 point on average.

| Setting | Average top-1 out of 300, validation photos |
|---|---|
| **Kept: `ViT-B-32`, `alpha` 10,000, voxels scaled over all sessions** | **51.6%** |
| Voxels scaled within each session | 51.2% |
| Larger CLIP model, `ViT-L-14` | 49.6% |
| `alpha` 30,000 | 48.9% |
| `alpha` 3,000 | 48.8% |

To repeat them, run `compare_changes.py`, or `make_embeddings.py --large` and then
`compare_clip.py`. The larger CLIP model takes hours on a CPU.

## The final test

The official test photos are scored once, with settings already committed to Git. The
script stops if the code or settings have uncommitted changes, or if results already
exist. Rehearse first, because the rehearsal uses validation photos instead:

```powershell
.venv\Scripts\python final_test.py --rehearsal
.venv\Scripts\python final_test.py
.venv\Scripts\python make_figures.py
```

The last command makes the results table and the plot from the saved results.

## Studying the mistakes

This summarises the final model's mistakes as totals, and draws where the right photo
landed in the ranking. It does not change or retest the model:

```powershell
.venv\Scripts\python analyse_failures.py
.venv\Scripts\python make_figures.py
```

Then open `notebooks/02_failure_analysis.ipynb` to see examples chosen by fixed rules.
Clear its outputs before you commit it, because they contain NSD photos.

## Running the tests

The tests use made-up data. They need no internet and no NSD data:

```powershell
.venv\Scripts\python -m pytest
```

## Built versus reused

| Built in this project so far | Reused from others |
|---|---|
| The minimal file list and safe downloader | NSD brain recordings, collected by the NSD team |
| Trial table, grouped validation split and leakage checks | Preprocessed `subj01` files and the official test split, from the MindEye2 authors |
| Retrieval metric and mean baseline | NumPy for the calculations |
| Ridge tuning and shuffled control | scikit-learn's `Ridge` and `StandardScaler` |
| Script that applies CLIP to the photos | Pretrained CLIP weights from LAION, through OpenCLIP |
| Tests for all of the above | Open-source Python libraries, listed in `requirements.txt` |

## Credits

- Allen et al. (2021), [A massive 7T fMRI dataset to bridge cognitive neuroscience
  and artificial intelligence](https://doi.org/10.1038/s41593-021-00962-x).
- Scotti et al. (2024), [MindEye2: Shared-Subject Models Enable fMRI-To-Image With
  1 Hour of Data](https://proceedings.mlr.press/v235/scotti24a.html).
