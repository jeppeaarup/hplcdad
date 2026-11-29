"""Draw the hplcdad window icon (a chromatogram on a dark tile) without Pillow.

Run from the repository root:  python tools/make_icon.py
Writes src/hplcdad/icons/icon.png (256 px) and icon.ico (16-256 px).
"""
import struct
import zlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

OUT = Path(__file__).resolve().parent.parent / "src" / "hplcdad" / "icons"
BIG = 1024                      # drawn at 1024 px, then averaged down
TILE = np.array([0x1B, 0x2F, 0x4B, 255]) / 255
LINE = np.array([0xFF, 0xB3, 0x47, 255]) / 255


def draw():
    coords = (np.arange(BIG) + 0.5) / BIG
    x, y = np.meshgrid(coords, coords)

    # Rounded-square tile (signed distance, anti-aliased over one pixel).
    half, radius = 0.5, 0.18
    qx, qy = np.abs(x - 0.5) - (half - radius), np.abs(y - 0.5) - (half - radius)
    sdf = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - radius
    tile = np.clip(0.5 - sdf * BIG, 0, 1)

    # Chromatogram: baseline plus three Gaussian peaks, y measured downwards.
    cx = np.linspace(0.14, 0.86, 4000)
    peaks = sum(h * np.exp(-0.5 * ((cx - c) / w) ** 2)
                for h, c, w in [(0.30, 0.30, 0.030), (0.58, 0.50, 0.034), (0.40, 0.69, 0.030)])
    cy = 0.76 - peaks
    dist, _ = cKDTree(np.c_[cx, cy]).query(np.c_[x.ravel(), y.ravel()])
    line = np.clip(0.5 - (dist.reshape(x.shape) - 0.028) * BIG, 0, 1)
    rgb = TILE[:3] * (1 - line[..., None]) + LINE[:3] * line[..., None]
    return rgb, tile


def render(size, drawing):
    rgb_big, tile = drawing
    k = BIG // size
    def down(a):
        return a.reshape(size, k, size, k, *a.shape[2:]).mean(axis=(1, 3))
    alpha = down(tile)
    rgb = down(rgb_big * tile[..., None]) / np.maximum(alpha[..., None], 1e-9)
    return (np.dstack([rgb, alpha]) * 255 + 0.5).astype(np.uint8)


def png_bytes(img):
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[r].tobytes() for r in range(h))
    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def ico_bytes(sizes, drawing):
    images = [png_bytes(render(s, drawing)) for s in sizes]
    header = struct.pack("<HHH", 0, 1, len(sizes))
    offset = 6 + 16 * len(sizes)
    entries = b""
    for s, data in zip(sizes, images):
        entries += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    return header + entries + b"".join(images)


if __name__ == "__main__":
    drawing = draw()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "icon.png").write_bytes(png_bytes(render(256, drawing)))
    (OUT / "icon.ico").write_bytes(ico_bytes([16, 32, 64, 128, 256], drawing))
    print("wrote", OUT)
