"""Run the stitcher and check the result.

    python main.py                         check against the test data from prepare_data.py
    python main.py --images a.jpg b.jpg    stitch your own photos (in left-to-right order)
    python main.py --folder data/myphotos  stitch every image in a folder, any file names,
                                           in name order (img2 before img10)

Your own photos (e.g. edited by hand) have no known answer, so each pair is checked
against OpenCV's homography, its reprojection error and how well the overlap agrees.
Panoramas and match pictures are written to output/.

Add --fill to also save each panorama with its black borders filled in (cv2.inpaint),
and/or --crop to also save it cropped to the largest rectangle with no black border.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys

import cv2
import numpy as np

from stitcher.features import detect_and_describe, match_ratio_test
from stitcher.homography import apply_homography, ransac_homography
from stitcher.pipeline import _shrink, align_images, stitch
from stitcher.warp import warp_to_canvas

ROOT = os.path.dirname(os.path.abspath(__file__))   # so it works from any folder

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
own = ap.add_mutually_exclusive_group()
own.add_argument("--images", nargs="+", help="photos to stitch, left to right")
own.add_argument("--folder", help="folder of photos to stitch, sorted by file name")
ap.add_argument("--data", default=os.path.join(ROOT, "data", "synthetic"),
                help="test data folder (default: data/synthetic)")
ap.add_argument("--ratio", type=float, default=0.7, help="Lowe ratio threshold")
ap.add_argument("--thresh", type=float, default=3.0, help="RANSAC inlier threshold (px)")
ap.add_argument("--tol", type=float, default=2.0, help="max corner error (px) to count as PASS")
ap.add_argument("--fill", action="store_true",
                help="also save a copy with the empty black borders filled in (cv2.inpaint)")
ap.add_argument("--crop", action="store_true",
                help="also save a copy cropped to the largest rectangle with no empty pixels")
args = ap.parse_args()

OUT = os.path.join(ROOT, "output")
os.makedirs(OUT, exist_ok=True)


def read(path):
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"could not read {path}")
    return img


def corner_error(H_est, H_true, shape):
    """Mean distance (px) between where the two homographies send the image corners."""
    h, w = shape[:2]
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)
    diff = apply_homography(H_est, corners) - apply_homography(H_true, corners)
    return float(np.linalg.norm(diff, axis=1).mean())


def warn_if_stale(files):
    """The images and their answer key must be exactly what prepare_data.py made.
    Compares file fingerprints with its manifest.json (file times are not enough:
    copying a file in Explorer keeps its old time)."""
    manifest = os.path.join(args.data, "manifest.json")
    fix = "  Re-run prepare_data.py, or stitch your own images with --images / --folder."
    if not os.path.exists(manifest):
        print("  WARNING: no manifest.json, so it can't be confirmed that these images "
              "match their answer key.\n" + fix)
        return
    with open(manifest) as fh:
        known = json.load(fh)
    changed = []
    for f in files:
        with open(f, "rb") as fh:
            if known.get(os.path.relpath(f, args.data).replace("\\", "/")) != \
                    hashlib.sha1(fh.read()).hexdigest():
                changed.append(os.path.basename(f))
    if changed:
        print(f"  WARNING: changed after prepare_data.py ran: {', '.join(changed)}. The error "
              "below is measured against the wrong answer.\n" + fix)


def empty_mask(pano):
    """Canvas pixels no image covered: pure black and connected to the canvas edge,
    so dark parts inside the photo are left alone."""
    black = (pano.max(axis=2) == 0).astype(np.uint8)
    _, labels = cv2.connectedComponents(black)
    edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    edge = edge[edge > 0]
    return np.isin(labels, edge)


def largest_rectangle(valid):
    """Largest axis-aligned rectangle of True pixels: (x, y, w, h).
    Row-by-row 'largest rectangle in a histogram' with a stack."""
    h, w = valid.shape
    heights = np.zeros(w, int)
    best = (0, 0, 0, 0, 0)                            # area, x, y, w, h
    for y in range(h):
        heights = np.where(valid[y], heights + 1, 0)
        stack = []                                    # (start column, height)
        for x, hx in enumerate(heights.tolist() + [0]):
            start = x
            while stack and stack[-1][1] >= hx:
                start, hs = stack.pop()
                if hs * (x - start) > best[0]:
                    best = (hs * (x - start), start, y - hs + 1, x - start, hs)
            stack.append((start, hx))
    return best[1:]


def save(res, name):
    print(f"  stitch: {'ok' if res.ok else 'FAILED - ' + res.message}",
          {k: v for k, v in res.stats.items() if k != "pairs"})
    if not res.ok:
        return
    path = os.path.join(OUT, name)
    cv2.imwrite(path, res.panorama)
    print(f"  saved {path}")
    if not (args.fill or args.crop):
        return
    base, ext = os.path.splitext(path)
    empty = empty_mask(res.panorama)
    print(f"  empty border: {empty.mean():.1%} of the canvas")
    if args.fill:
        # grow the mask by 2px so the dark fringe along the image edges is redone too
        mask = cv2.dilate(empty.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
        filled = cv2.inpaint(res.panorama, mask, 5, cv2.INPAINT_TELEA)
        cv2.imwrite(base + "_filled" + ext, filled)
        print(f"  saved {base}_filled{ext}  (border filled in: invented, not real image data)")
    if args.crop:
        x, y, w, h = largest_rectangle(~empty)
        H, W = empty.shape
        cv2.imwrite(base + "_cropped" + ext, res.panorama[y:y + h, x:x + w])
        print(f"  saved {base}_cropped{ext}  ({w}x{h}, keeps {w * h / (W * H):.0%} of the canvas)")


def check_pair_no_truth(a, b, k):
    """Checks for a pair with no known answer (e.g. photos edited by hand):
    our homography next to OpenCV's, inlier reprojection error, and how well the
    overlap agrees after warping. Saves the inlier matches as an image."""
    pts_a, des_a = detect_and_describe(a)
    pts_b, des_b = detect_and_describe(b)
    idx = match_ratio_test(des_a, des_b, args.ratio)
    print(f"\n  images ({k}, {k + 1}): {len(idx)} matches", end="")
    if len(idx) < 4:
        print(" - too few to align")
        return False
    src, dst = pts_a[idx[:, 0]], pts_b[idx[:, 1]]
    H, mask, _ = ransac_homography(src, dst, thresh=args.thresh)
    H_cv, _ = cv2.findHomography(src, dst, cv2.RANSAC, args.thresh)
    if H is None or H_cv is None:
        print(" - no consistent alignment")
        return False
    reproj = np.linalg.norm(apply_homography(H, src[mask]) - dst[mask], axis=1).mean()
    vs_cv = corner_error(H, H_cv, a.shape)
    rc, mc, rd, md = warp_to_canvas(a, b, H)
    both = mc & md
    overlap = np.median(np.abs(rc[both].astype(float) - rd[both])) if both.any() else float("nan")
    print(f", {int(mask.sum())} inliers ({mask.mean():.0%})")
    print(f"    inlier reprojection error: {reproj:.2f}px  (under ~{args.thresh:g}px is good)")
    print(f"    ours vs OpenCV homography: {vs_cv:.2f}px  (under {args.tol:g}px = same answer)")
    print(f"    overlap pixel difference:  {overlap:.1f} of 255  (small = images line up)")

    # inlier matches drawn between the two images, for a visual check
    h = max(a.shape[0], b.shape[0])
    pad = lambda im: cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT)
    vis = np.hstack([pad(a), pad(b)])
    for (x1, y1), (x2, y2) in zip(src[mask], dst[mask]):
        p1, p2 = (int(x1), int(y1)), (int(x2) + a.shape[1], int(y2))
        cv2.line(vis, p1, p2, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.circle(vis, p1, 3, (0, 0, 255), -1)
        cv2.circle(vis, p2, 3, (0, 0, 255), -1)
    path = os.path.join(OUT, f"matches_{k}_{k + 1}.jpg")
    cv2.imwrite(path, vis)
    print(f"    saved {path}")
    return vs_cv < args.tol


def stitch_own(paths):
    if len(paths) < 2:
        sys.exit("need at least two images")
    print("stitching, left to right:", *paths, sep="\n  ")
    images = [_shrink(read(p), 1200) for p in paths]   # same size the pipeline works at
    checks = [check_pair_no_truth(images[k], images[k + 1], k + 1) for k in range(len(images) - 1)]
    print()
    res = stitch(images, args.ratio, args.thresh)
    save(res, "panorama.jpg")
    print(f"\n== summary (no answer key: PASS = our homography matches OpenCV's within {args.tol:g}px)")
    for k, ok in enumerate(checks, 1):
        print(f"  {'PASS' if ok else 'FAIL'}  images ({k}, {k + 1})")
    print(f"  {'PASS' if res.ok else 'FAIL'}  panorama")
    return res.ok and all(checks)


def check_pair(folder):
    """Pair c.jpg -> d.jpg against H_true.npy, our RANSAC next to OpenCV's."""
    c, d = read(os.path.join(folder, "c.jpg")), read(os.path.join(folder, "d.jpg"))
    H_true = np.load(os.path.join(folder, "H_true.npy"))
    print("\n== pair c.jpg -> d.jpg")
    warn_if_stale([os.path.join(folder, f) for f in ("c.jpg", "d.jpg", "H_true.npy")])
    pts_c, des_c = detect_and_describe(c)
    pts_d, des_d = detect_and_describe(d)
    idx = match_ratio_test(des_c, des_d, args.ratio)
    if len(idx) < 4:
        print(f"  FAIL: only {len(idx)} matches, need at least 4")
        return False
    src, dst = pts_c[idx[:, 0]], pts_d[idx[:, 1]]
    H, mask, iters = ransac_homography(src, dst, thresh=args.thresh)
    if H is None:
        print("  FAIL: no homography found")
        return False
    H_cv, _ = cv2.findHomography(src, dst, cv2.RANSAC, args.thresh)
    err, err_cv = corner_error(H, H_true, c.shape), corner_error(H_cv, H_true, c.shape)
    print(f"  {len(idx)} matches, {int(mask.sum())} inliers, {iters} RANSAC iterations")
    print(f"  corner error: ours {err:.2f}px, OpenCV {err_cv:.2f}px")
    save(stitch([c, d], args.ratio, args.thresh), "pair.jpg")
    return err < args.tol


def check_views(folder):
    """Multi-view set against ref_to_true.npy."""
    truth = np.load(os.path.join(folder, "ref_to_true.npy"))
    views = [read(os.path.join(folder, f"view_{k}.jpg")) for k in range(len(truth))]
    name = os.path.basename(os.path.normpath(folder))
    print(f"\n== {name}: {len(views)} views")
    warn_if_stale([os.path.join(folder, f"view_{k}.jpg") for k in range(len(truth))]
                  + [os.path.join(folder, "ref_to_true.npy")])
    ref_to, ref, pair_stats, err = align_images(views, args.ratio, args.thresh)
    for st in pair_stats:
        print(f"  views {st['pair']}: {st['matches']} matches, {st['inliers']} inliers")
    if ref_to is None:
        print("  FAIL:", err)
        return False
    errs = [corner_error(ref_to[k], truth[k], views[ref].shape) for k in range(len(views))]
    print(f"  reference view {ref}; corner error per view (px):",
          " ".join(f"{e:.2f}" for e in errs))
    save(stitch(views, args.ratio, args.thresh), f"{name}.jpg")
    return max(errs) < args.tol


def folder_images(folder):
    """Images in a folder, in natural order: img2 before img10."""
    if not os.path.isdir(folder):
        sys.exit(f"folder not found: {folder}")
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
    paths = [p for p in glob.glob(os.path.join(folder, "*")) if p.lower().endswith(exts)]
    key = lambda p: [int(t) if t.isdigit() else t.lower()
                     for t in re.split(r"(\d+)", os.path.basename(p))]
    paths.sort(key=key)
    if len(paths) < 2:
        sys.exit(f"need at least two images in {folder}, found {len(paths)}")
    return paths


if args.images or args.folder:
    paths = args.images or folder_images(args.folder)
    sys.exit(0 if stitch_own(paths) else 1)

if not os.path.exists(os.path.join(args.data, "H_true.npy")):
    sys.exit(f"no test data in {args.data}. run:  python prepare_data.py path/to/photo.jpg\n"
             "or stitch your own photos:  python main.py --folder path/to/folder")

results = {"pair": check_pair(args.data)}
for f in sorted(glob.glob(os.path.join(args.data, "*", "ref_to_true.npy"))):
    folder = os.path.dirname(f)
    results[os.path.basename(folder)] = check_views(folder)

print(f"\n== summary (PASS = corner error under {args.tol}px)")
for name, ok in results.items():
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
sys.exit(0 if all(results.values()) else 1)
