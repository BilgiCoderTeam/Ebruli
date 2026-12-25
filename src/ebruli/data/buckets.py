"""En-boy oranına göre kova: kırpmayı azaltır, aynı yığındaki görseller aynı boydadır."""

from __future__ import annotations

from PIL import Image

STEP = 32  # VAE 8× küçültür, transformer 2×2 yamalar → 16; 32 eşit yamalı ve az kovalı


def buckets(resolution: int, max_ratio: float = 2.0) -> list[tuple[int, int]]:
    area, out = resolution * resolution, set()
    w = STEP * round(resolution / max_ratio**0.5 / STEP)
    while w <= resolution * max_ratio**0.5 + STEP:
        h = STEP * round(area / w / STEP)
        if max(w, h) / min(w, h) <= max_ratio + 0.1:
            out.add((w, h))
        w += STEP * 2
    out.add((resolution, resolution))
    return sorted(out)


def nearest(width: int, height: int, options: list[tuple[int, int]]) -> tuple[int, int]:
    r = width / height
    return min(options, key=lambda b: abs(b[0] / b[1] - r) / r)


def fit(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Oranı bozmadan doldurur, taşanı ortadan kırpar."""
    w, h = size
    s = max(w / img.width, h / img.height)
    img = img.resize((max(w, round(img.width * s)), max(h, round(img.height * s))), Image.Resampling.LANCZOS)
    x, y = (img.width - w) // 2, (img.height - h) // 2
    return img.crop((x, y, x + w, y + h))
