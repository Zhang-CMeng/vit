import cv2 as cv
import numpy as np


def mask(a):
    closed = cv.morphologyEx(
        cv.threshold(a, 20, 255, 0)[1], cv.MORPH_CLOSE, np.ones((9, 9), np.uint8)
    )
    c, h = cv.findContours(closed, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    m = np.zeros_like(a)
    if h is None:
        return m
    keep = [
        i for i, v in enumerate(c) if h[0, i, 3] < 0 and cv.contourArea(v) >= 400000
    ]
    for i in keep:
        cv.drawContours(m, c, i, 255, -1)
    for i in range(len(c)):
        if h[0, i, 3] in keep:
            cv.drawContours(m, c, i, 0, -1)
    return m


def align(t, a):
    small = lambda v: cv.resize(v, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA)
    try:
        score, w = cv.findTransformECC(
            small(t),
            small(a),
            np.eye(2, 3, dtype=np.float32),
            cv.MOTION_TRANSLATION,
            (3, 50, 0.0001),
        )
    except cv.error:
        return -1, None
    w[:, 2] *= 4
    return score, cv.warpAffine(
        a, w, a.shape[::-1], flags=cv.INTER_LINEAR | cv.WARP_INVERSE_MAP
    )


def boxes(d, h, e):
    b = cv.threshold(d, h, 255, 0)[1]
    if e:
        x, y, w, z = cv.boundingRect(b)
        if w * z:
            c = b[y : y + z, x : x + w]
            c[:] = cv.erode(c, np.ones((3, 3), np.uint8))
    st = cv.connectedComponentsWithStats(b)[2][1:]
    return sorted(st[st[:, 4] >= 30].tolist(), key=lambda b: -b[4])


def supplement(d, base, med):
    extra = []
    for b in [b for b in boxes(d, 100, 0) if b[4] >= 100] + boxes(d, 50, 0):
        x, y, w, h, s = b
        if s < 70 or max(w, h) > 240:
            continue
        ref = med[max(0, y - 6) : y + h + 6, max(0, x - 6) : x + w + 6]
        if ref.mean() < 140 or ref.std() > 22:
            continue
        if any(
            X - 12 <= x + w / 2 <= X + W + 12 and Y - 12 <= y + h / 2 <= Y + H + 12
            for X, Y, W, H, _ in base + extra
        ):
            continue
        extra.append(b)
        if len(extra) == 4:
            break
    return extra


def roi(a, b, size):
    x, y, w, h = b[:4]
    s = min(min(a.shape), max(224, 2 * max(w, h)))
    x = max(0, min(a.shape[1] - s, x + w // 2 - s // 2))
    y = max(0, min(a.shape[0] - s, y + h // 2 - s // 2))
    return cv.resize(a[y : y + s, x : x + s], (size, size), interpolation=cv.INTER_AREA)
