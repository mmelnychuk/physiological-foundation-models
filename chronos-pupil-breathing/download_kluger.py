"""Download the Kluger, Gross & Keitel (2024) resting-state preprocessed data from OSF.

Paper: Kluger DS, Gross J, Keitel C (2024) "A dynamic link between respiration and arousal",
J Neurosci. Project page: https://osf.io/ysb3g  (file: preproc_rest.zip, about 400 MB).
Files are NOT redistributed in this repository; this script fetches them from the authors' OSF page.
No licence is stated on the OSF page: please cite the paper and link the OSF project.
"""
import urllib.request, zipfile, pathlib
OUT = pathlib.Path("data/kluger"); OUT.mkdir(parents=True, exist_ok=True)
URL = "https://osf.io/download/ktfvq/"
zp = OUT / "preproc_rest.zip"
if not zp.exists():
    urllib.request.urlretrieve(URL, zp)
with zipfile.ZipFile(zp) as z:
    z.extractall(OUT)
print("done:", OUT)
