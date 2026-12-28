"""Single-template inspection with a persistent local JSON-lines worker."""

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
if (ASSETS / "deps").is_dir():
    sys.path.insert(0, str(ASSETS / "deps"))

import numpy as np
import torch
from torch.nn import functional as F

from .backbone import load_model
from .lora import apply_qkv_lora, load_lora_state
from .vision import align, boxes, cv, roi, supplement


def make_model():
    net = load_model(ASSETS / "dinov2_vits14_reg4_pretrain.pth")
    apply_qkv_lora(net, 4, 8, 16)
    return net.eval()


def read_image(path):
    image = cv.imdecode(np.fromfile(path, dtype=np.uint8), cv.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unreadable image")
    return cv.cvtColor(image, cv.COLOR_BGR2GRAY)


def normalize(images, device):
    x = torch.as_tensor(images, device=device).float()[:, None] / 255
    return (
        x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]


class Detector:
    def __init__(self):
        self.config = json.loads(
            (ROOT / "config/detector.json").read_text(encoding="utf8")
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = make_model()
        load_lora_state(
            self.net,
            torch.load(ASSETS / "contrast.pt", map_location="cpu", weights_only=True),
        )
        self.net.to(self.device)
        cv.setNumThreads(4)

    def template(self, view):
        if view not in self.config["limits"]:
            raise ValueError("Unknown view")
        return self._load_template(view)

    @staticmethod
    @lru_cache(maxsize=2)
    def _load_template(view):
        with np.load(ASSETS / (view + ".npz")) as data:
            return data["t"], data["m"], data["med"]

    @torch.inference_mode()
    def score(self, template, image, regions):
        if not regions:
            return []
        pairs = np.stack(
            [roi(frame, b, 224) for b in regions for frame in (template, image)]
        )
        tokens = self.net.forward_features(normalize(pairs, self.device))[
            "x_norm_patchtokens"
        ]
        z = F.normalize(tokens, dim=-1)
        distance = 1 - (z[::2] * z[1::2]).sum(-1)
        values = distance.amax(1).tolist()
        if not np.isfinite(values).all():
            raise ValueError("Invalid model output")
        return values

    def inspect(self, image, view=None):
        cfg = self.config
        if not view:
            thumb = cv.resize(image, (128, 96), interpolation=cv.INTER_AREA).astype(
                float
            )

            def diff(v):
                ref = cv.resize(
                    self.template(v)[2], (128, 96), interpolation=cv.INTER_AREA
                )
                return np.abs(thumb - ref).mean()

            distance, view = min((diff(v), v) for v in cfg["auto_views"])
            if distance > cfg["view_distance"]:
                return {"decision": "VIEW_REVIEW"}
        t, mask, med = self.template(view)
        if image.shape != t.shape:
            return {"decision": "SIZE_REVIEW"}
        ecc, aligned = align(t, image)
        if aligned is None or not np.isfinite(ecc) or ecc < cfg["min_ecc"]:
            return {"decision": "ALIGN_REVIEW"}
        d = cv.bitwise_and(cv.absdiff(cv.GaussianBlur(aligned, (3, 3), 0), t), mask)
        primary = [b for b in boxes(d, cfg["threshold"], 0) if b[4] >= cfg["min_area"]][
            : cfg["max_primary"]
        ]
        regions = primary + supplement(d, primary, med)
        scores = self.score(med, aligned, regions)
        threshold = cfg["limits"][view]
        return {
            "decision": "SUSPECT" if any(v > threshold for v in scores) else "NO_ALARM",
            "view": view,
            "threshold": threshold,
            "boxes": regions,
            "scores": scores,
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="*")
    p.add_argument("--view")
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()
    if not args.worker and not args.images:
        p.error("Supply image paths or --worker")
    detector = Detector()
    failed = False
    for item in sys.stdin if args.worker else args.images:
        try:
            req = (
                json.loads(item) if args.worker else {"image": item, "view": args.view}
            )
            result = detector.inspect(read_image(req["image"]), req.get("view"))
            result["image"] = req["image"]
        except Exception as exc:  # noqa: BLE001 - isolate malformed worker requests
            result = {"decision": "ERROR", "message": str(exc)}
            failed = True
        print(json.dumps(result, allow_nan=False), flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
