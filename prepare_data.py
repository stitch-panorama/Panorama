"""Turn one photo into test data with a known answer.

    python prepare_data.py path/to/photo.jpg

Writes to data/synthetic/:
  source.jpg              the photo
  c.jpg, d.jpg, H_true.npy  an overlapping pair and the true homography (tools/make_pair.py)
  views5/, views9/        5 and 9 overlapping views and their true positions (tools/make_views.py)
  manifest.json           fingerprints of all of the above, so main.py can tell if any was changed
"""
import argparse
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("image", help="a sharp, wide, detailed photo (jpg, png or avif)")
ap.add_argument("--views", type=int, nargs="+", default=[5, 9],
                help="number of views in each multi-view set (default: 5 9)")
ap.add_argument("--seed", type=int, default=7, help="random seed for the view transforms")
args = ap.parse_args()
if any(n < 2 for n in args.views):
    sys.exit("--views: each set needs at least 2 views")

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "data", "synthetic")
SOURCE = os.path.join(OUT, "source.jpg")

img = cv2.imread(args.image)
if img is None:                       # e.g. AVIF, which OpenCV cannot read
    try:
        from PIL import Image
        import pillow_avif  # noqa: F401  (registers AVIF with Pillow)
        img = cv2.cvtColor(np.array(Image.open(args.image).convert("RGB")), cv2.COLOR_RGB2BGR)
    except Exception as e:
        sys.exit(f"could not read {args.image}: {e}")
h, w = img.shape[:2]
if w < 1200:
    print(f"warning: photo is only {w}px wide; 1200px or more works best")

os.makedirs(OUT, exist_ok=True)
# clear the previous test data, so no view set from an older photo is left behind
for old in glob.glob(os.path.join(OUT, "views*")):
    shutil.rmtree(old)
for name in ("c.jpg", "d.jpg", "H_true.npy", "manifest.json"):
    if os.path.exists(os.path.join(OUT, name)):
        os.remove(os.path.join(OUT, name))
if not (os.path.exists(SOURCE) and os.path.samefile(args.image, SOURCE)):
    cv2.imwrite(SOURCE, img, [cv2.IMWRITE_JPEG_QUALITY, 95])   # (don't re-save it onto itself)
print(f"source: {args.image} ({w}x{h}) -> data/synthetic/source.jpg")


def run(*cmd):
    sys.stdout.flush()                # keep our messages in order with the tool's output
    subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)


print("\n-- pair (c.jpg, d.jpg), true homography:")
run("tools/make_pair.py")
for n in args.views:
    print(f"\n-- {n} views -> data/synthetic/views{n}/")
    run("tools/make_views.py", "data/synthetic/source.jpg", f"data/synthetic/views{n}",
        "-n", str(n), "--seed", str(args.seed))

# fingerprint every generated file; main.py warns if any is replaced or edited later
manifest = {}
for f in sorted(glob.glob(os.path.join(OUT, "**", "*"), recursive=True)):
    if os.path.isfile(f) and not f.endswith("manifest.json"):
        with open(f, "rb") as fh:
            manifest[os.path.relpath(f, OUT).replace("\\", "/")] = hashlib.sha1(fh.read()).hexdigest()
with open(os.path.join(OUT, "manifest.json"), "w") as fh:
    json.dump(manifest, fh, indent=1)
print("\ndone. now run:  python main.py")
