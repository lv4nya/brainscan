# Image Retrieval from fMRI Using NSD

When someone looks at a photo in an MRI scanner, the scanner records a pattern of
brain activity. This project asks: given only that pattern, can a simple model
pick the right photo out of 300 candidates?

The plan is to turn each photo into numbers with a frozen, pretrained CLIP model,
then train a ridge regression to predict those numbers from brain activity.
Guessing at random would be right 1 time in 300, about 0.33%.

The project uses one participant, `subj01`. The model will be tested on images
`subj01` saw that were held out from training. It is not tested on other people.

**Status:** Milestone 1, project setup and a safe downloader. There are no results
yet.

## Setup

You need Python 3.10 or newer. In Windows PowerShell, from this folder:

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

## Running the tests

The tests use made-up file sizes. They need no internet and no NSD data:

```powershell
.venv\Scripts\python -m pytest
```

## Built versus reused

| Built in this project so far | Reused from others |
|---|---|
| The minimal file list and safe downloader | NSD brain recordings, collected by the NSD team |
| Tests for the downloader | Preprocessed `subj01` files and the official test split, from the MindEye2 authors |
| | The `huggingface_hub` and `pytest` libraries |

## Credits

- Allen et al. (2021), [A massive 7T fMRI dataset to bridge cognitive neuroscience
  and artificial intelligence](https://doi.org/10.1038/s41593-021-00962-x).
- Scotti et al. (2024), [MindEye2: Shared-Subject Models Enable fMRI-To-Image With
  1 Hour of Data](https://proceedings.mlr.press/v235/scotti24a.html).
