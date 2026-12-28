"""Build a view template or estimate its score threshold on separate good images."""

import argparse
from pathlib import Path

from .detect import ASSETS, Detector, cv, np, read_image
from .vision import align, boxes, mask


def build(paths, target):
    if len(paths) < 3 or len(paths) % 2 == 0:
        raise ValueError("Provide an odd number of at least three aligned good images")
    images = [read_image(p) for p in paths]
    med = np.median(np.stack(images), axis=0).astype(np.uint8)
    m = mask(images[0])
    if not m.any():
        raise ValueError("No foreground. Check mask thresholds and image scale.")
    ASSETS.mkdir(exist_ok=True)
    with target.open("xb") as stream:
        np.savez(stream, med=med, t=cv.GaussianBlur(med, (3, 3), 0), m=m)


def calibrate(paths, view):
    detector = Detector()
    t, m, med = detector.template(view)
    y, x = np.where(m[::8, ::8] > 0)
    controls = [
        [int(x[z]) * 8, int(y[z]) * 8, 1, 1]
        for z in np.linspace(0, len(x) - 1, 12, dtype=int)
    ]
    scores = []
    for p in paths:
        ecc, a = align(t, read_image(p))
        if a is None or ecc < detector.config["min_ecc"]:
            raise ValueError(f"Alignment failed: {p}")
        d = cv.bitwise_and(cv.absdiff(cv.GaussianBlur(a, (3, 3), 0), t), m)
        # Original calibration uses controls and the largest sub-threshold component.
        stats = cv.connectedComponentsWithStats(cv.threshold(d, 100, 255, 0)[1])[2][1:]
        candidates = boxes(d, 100, 3)
        probes = [b for b in candidates if b[4] >= 500]
        if not probes and len(stats):
            binary = cv.threshold(d, 100, 255, 0)[1]
            X, Y, W, H = cv.boundingRect(binary)
            sub = binary[Y : Y + H, X : X + W]
            sub[:] = cv.erode(sub, np.ones((3, 3), np.uint8))
            parts = cv.connectedComponentsWithStats(binary)[2][1:]
            if len(parts):
                probes = [parts[parts[:, 4].argmax()].tolist()]
        regions = probes + controls
        for start in range(0, len(regions), 12):
            scores.extend(detector.score(med, a, regions[start : start + 12]))
    print(view, float(np.quantile(scores, 0.90)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["template", "calibrate"])
    parser.add_argument("view")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if not args.view.replace("_", "").isalnum():
        parser.error("Invalid view ID")
    paths = sorted(
        p
        for p in args.folder.iterdir()
        if p.suffix.lower() in {".png", ".bmp", ".jpg", ".jpeg"}
    )
    if not paths:
        parser.error("No images found")
    if args.action == "template":
        build(paths, ASSETS / (args.view + ".npz"))
    else:
        calibrate(paths, args.view)
