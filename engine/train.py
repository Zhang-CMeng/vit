"""Generate synthetic training triplets from good frames grouped by view."""

import argparse
import itertools
from pathlib import Path

from .detect import ASSETS, F, cv, make_model, np, read_image, torch
from .lora import named_lora_parameters
from .vision import align, roi

device = "cuda" if torch.cuda.is_available() else "cpu"


def synth(a, y, x, k, s, rng):
    b = a.copy()
    q = b[y - 144 : y + 144, x - 144 : x + 144]
    yy, xx = np.mgrid[-144:144, -144:144]
    theta = rng.uniform(0, np.pi)
    u = xx * np.cos(theta) + yy * np.sin(theta)
    v = yy * np.cos(theta) - xx * np.sin(theta)
    rad = [11, 21, 35][s]
    if k == "scratch":
        d = np.abs(v - 2 * np.sin(u / 25))
        alpha = (d < [2, 4, 7][s]) & (abs(u) < [54, 82, 110][s])
        delta = alpha * 0.82 * q
    elif k == "spot":
        alpha = np.hypot(u, v * 1.2) < rad * (1 + 0.09 * np.sin(np.arctan2(v, u) * 7))
        delta = alpha * 0.87 * q
    elif k == "crack":
        line = np.interp(u, np.linspace(-100, 100, 17), rng.uniform(-12, 12, 17))
        alpha = (np.abs(v - line) < [2, 4, 6][s]) & (abs(u) < [52, 76, 100][s])
        delta = alpha * 0.93 * q
    else:
        z = np.hypot(u, v * 1.15) / rad
        delta = 155 * (u / rad) * np.exp(-1.2 * z * z) * 2
    q[:] = np.clip(
        q.astype(float) - cv.GaussianBlur(delta, (9, 9), 1.25), 0, 255
    ).round()
    return b


def triples(folder):
    rng = np.random.default_rng(72461)
    triples = []
    for path in sorted(folder.glob("*/*")):
        if path.suffix.lower() not in {".png", ".bmp", ".jpg", ".jpeg"}:
            continue
        with np.load(ASSETS / (path.parent.name + ".npz")) as z:
            t, m, med = z["t"], z["m"], z["med"]
        ecc, a = align(t, read_image(path))
        if a is None or ecc < 0.5:
            raise ValueError(f"Alignment failed: {path}")
        if a.shape != (3840, 5120):
            raise ValueError("Training expects 5120 x 3840 images")
        mask8 = cv.resize(
            cv.bitwise_and(m, cv.inRange(a, 145, 255)),
            (640, 480),
            interpolation=cv.INTER_AREA,
        )
        dist = cv.distanceTransform((mask8 > 235).astype("uint8"), cv.DIST_L2, 5)
        if not dist.any():
            raise ValueError("No bright training region")
        ys, xs = np.where(dist >= min(16, dist.max() * 0.83))
        for k, s in itertools.product(["scratch", "spot", "dent", "crack"], range(3)):
            idx = rng.integers(len(xs))
            x = int(np.clip(xs[idx] * 8 + 4, 256, 4864))
            y = int(np.clip(ys[idx] * 8 + 4, 256, 3584))
            good = a[y - 256 : y + 256, x - 256 : x + 256]
            bad = synth(good, 256, 256, k, s, rng)
            width = [110, 165, 210][s] if k in ("scratch", "crack") else 96
            b = [int(256 - width // 2 + rng.integers(-16, 17)) for _ in range(2)] + [
                width,
                width,
            ]
            triples.append(
                [
                    roi(im, b, 224)
                    for im in (med[y - 256 : y + 256, x - 256 : x + 256], good, bad)
                ]
            )
    return np.array(triples)


@torch.no_grad()
def encode(m, x):
    a = torch.as_tensor(x, device=device).float()[:, None] / 255
    a = (a - a.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / a.new_tensor(
        [0.229, 0.224, 0.225]
    )[None, :, None, None]
    z = m.prepare_tokens(a)
    for block in m.blocks[:-4]:
        z = block(z)
    return z


def train(folder, output):
    torch.manual_seed(2026)
    m = make_model().to(device)
    data = triples(folder)
    if len(data) == 0:
        raise ValueError("Expected images in training/<view>/")
    print("triples", data.shape, flush=True)
    z = torch.cat(
        [
            encode(m, b.reshape(-1, 224, 224))
            for b in np.array_split(data, (len(data) + 5) // 6)
        ]
    ).reshape(len(data), 3, 261, 384)
    opt = torch.optim.AdamW([p for _, p in named_lora_parameters(m)], lr=0.00035)
    for e in range(5):
        vals = []
        for ids in torch.randperm(len(data)).split(10):
            x = z[ids].flatten(0, 1)
            for block in m.blocks[-4:]:
                x = block(x)
            ref, pos, neg = (
                F.normalize(m.norm(x)[:, 5:], dim=-1).reshape(-1, 3, 256, 384).unbind(1)
            )
            dpos = 1 - (ref * pos).sum(-1)
            dneg = 1 - (ref * neg).sum(-1)
            delta = np.abs(data[ids.numpy(), 1].astype(float) - data[ids.numpy(), 2])
            mask = torch.tensor(
                delta.reshape(-1, 16, 14, 16, 14).max((2, 4)).reshape(-1, 256) > 15,
                device=device,
            )
            bad = dneg.masked_fill(~mask, -1).amax(1)
            ok = dpos.amax(1)
            loss = (
                F.relu(0.45 + ok - bad) + 0.15 * ok + 0.3 * F.relu(0.85 - bad)
            ).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            vals.append(loss.item())
        print(e, np.mean(vals), flush=True)
    torch.save({k: v.detach().cpu() for k, v in named_lora_parameters(m)}, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, default=ASSETS / "candidate.pt")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    train(args.folder, args.output)
