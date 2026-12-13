"""Download the public participants table of OpenNeuro ds003969 (CC0) to splits/participants_ds003969.tsv.

The EEG recordings themselves are downloaded block by block by analysis/run_prep_clean_all74.py
(from the public OpenNeuro S3 bucket) and are never stored in this repository.
Run from the ubm-eeg-breathing folder:  python get_participants.py
"""
import os
import urllib.request

URL = "https://s3.amazonaws.com/openneuro.org/ds003969/participants.tsv"
OUT = os.path.join("splits", "participants_ds003969.tsv")

if __name__ == "__main__":
    os.makedirs("splits", exist_ok=True)
    urllib.request.urlretrieve(URL, OUT)
    with open(OUT) as f:
        n = sum(1 for _ in f) - 1
    print(f"wrote {OUT} ({n} participants)")
