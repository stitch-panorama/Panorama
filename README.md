# Panorama Stitcher

A panorama stitching application built for COMP 493 (Computer Vision), Kathmandu University.
Feature matching with SIFT, a from-scratch homography (DLT) and RANSAC, warping and blending.

## Pipeline
SIFT keypoints -> ratio-test matching -> RANSAC homography -> chaining -> warping -> gain compensation -> feather blending

## Status
- [x] Feature matching
- [x] Homography from 4 point pairs (DLT, normalized)
- [x] RANSAC (matches OpenCV on test data)
- [x] Warping and canvas
- [x] Blending (feathering + gain compensation)
- [x] Multi-image stitching (homographies chained to the middle image)
- [x] Command-line interface and evaluation (`main.py`, `prepare_data.py`)

## Setup
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Quick start
```
python -m pytest -v                          # 1. unit tests
python prepare_data.py path\to\photo.jpg     # 2. make test data with a known answer
python main.py                               # 3. stitch it and measure the error
python main.py --folder path\to\photos       # 4. stitch your own photos
```

## Usage

### 1. Unit tests: `python -m pytest -v`
Tests in `tests/` check each part of the math on small arrays where the answer is known:
homography from 4 points, RANSAC rejecting outliers, chaining, canvas size, blend weights
and exposure (gain) compensation. They need no images.

### 2. Make test data: `python prepare_data.py photo.jpg`
Takes one sharp, detailed photo (jpg, png or avif; 1200px wide or more works best) and
cuts it into overlapping pieces with small known rotations, scalings and perspective tilts.
Because each transformation is known, the stitcher's error can be measured in pixels.

Writes to `data/synthetic/` (replacing the previous test data):

| File | Contents |
|---|---|
| `source.jpg` | the photo |
| `c.jpg`, `d.jpg`, `H_true.npy` | an overlapping pair and the true homography between them |
| `views5/`, `views9/` | 5 and 9 overlapping views, with their true positions in `ref_to_true.npy` |
| `manifest.json` | fingerprints of every file, so `main.py` can tell if one was changed |

Options: `--views 5 9 12` picks the view sets (use 5 or more: with fewer, neighbouring
views barely overlap), `--seed` changes the random transformations.

Do not edit or replace these files by hand: the answer keys would no longer match the
images. `main.py` detects this and prints a warning.

### 3. Check against the known answer: `python main.py`
Stitches the test data and compares the result with the true transformations.

```
== pair c.jpg -> d.jpg
  corner error: ours 0.22px, OpenCV 0.22px
== views9: 9 views
  reference view 4; corner error per view (px): 0.39 0.27 0.33 0.17 0.00 0.25 0.21 0.35 0.25
== summary (PASS = corner error under 2.0px)
  PASS  pair
  PASS  views5
  PASS  views9
```

*Corner error* is the mean distance in pixels between where the estimated and the true
homography place the image corners. Under 1px is close to perfect.

### 4. Stitch your own photos: `python main.py --folder <folder>` or `--images a.jpg b.jpg ...`
For real photos, or photos edited by hand. Images must overlap (about a third) and be in
left-to-right order. With `--folder`, files are sorted by name in natural order
(`img2` before `img10`), any names work, and jpg, png, bmp, tif and webp are read.

There is no true answer for these, so each neighbouring pair is checked by:
- **ours vs OpenCV homography**: our from-scratch RANSAC against `cv2.findHomography`
  (PASS if they agree within 2px)
- **inlier reprojection error**: how far matched points land from where the homography
  predicts (small is good)
- **overlap pixel difference**: how much the two images disagree where they overlap after
  warping (small is good; it rises if one image is brighter)
- **`matches_N_M.jpg`**: the inlier matches drawn as lines, for a visual check

If images do not overlap, it reports a failure (for example "too few matching features")
and does not produce a panorama.

### Options
| Option | Effect |
|---|---|
| `--fill` | also save each panorama with the black borders filled in (`cv2.inpaint`); the filled pixels are invented, not real image data |
| `--crop` | also save each panorama cropped to the largest rectangle with no black border |
| `--ratio 0.7` | Lowe ratio threshold for matching |
| `--thresh 3.0` | RANSAC inlier threshold in pixels |
| `--tol 2.0` | largest error in pixels that counts as PASS |
| `--data <folder>` | test data folder (default `data/synthetic`) |

Error measurements are always taken on the raw panorama, before filling or cropping.

### Output
Everything is written to `output/` (not tracked by git):

| File | From |
|---|---|
| `pair.jpg`, `views5.jpg`, `views9.jpg` | `python main.py` |
| `panorama.jpg`, `matches_N_M.jpg` | `--folder` / `--images` |
| `*_filled.jpg`, `*_cropped.jpg` | `--fill` / `--crop` |

## Project layout
```
stitcher/       the stitching code: features, homography (DLT + RANSAC), chain, warp, blend, pipeline
tests/          unit tests (pytest)
main.py         runs the stitcher and checks the results
prepare_data.py makes test data with a known answer from one photo
tools/          make_pair.py and make_views.py (used by prepare_data.py), convert_avif.py
experiments/    research scripts behind the results below and the report figures
results/        saved figures and CSV results from the experiments
data/           photos and generated test data (not tracked by git)
```

The experiment scripts run as modules from the project folder, for example
`python -m experiments.ransac_synthetic`. Most use the pair in `data/synthetic/`;
`chain_synthetic` takes a view folder: `python -m experiments.chain_synthetic data/synthetic/views5`.
They write into `results/`, replacing the saved figures.

## Results so far
Corner error (pixels) against the known true homography, by Lowe ratio threshold
(`experiments/ransac_synthetic.py`):

| Ratio | Least squares, all matches | Our RANSAC | OpenCV RANSAC |
|---|---|---|---|
| 0.6 | 22.72 | 0.08 | 0.08 |
| 0.7 | 681.71 | 0.08 | 0.08 |
| 0.8 | 989.76 | 0.08 | 0.09 |
| 0.9 | 860.10 | 0.07 | 0.05 |

## Credits
Test image: <photographer, source URL, license>
Team: Swarnim Bajracharya, Kshitiz Khanal
