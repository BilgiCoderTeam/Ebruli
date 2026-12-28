"""Okuyucunun eğitim verisi: yazısı kesin bilinen, hızlı 2B görseller. Yazıların bir kısmı bilerek bozuktur.

Hazır okuyucular iki türlü yanılıyor: "ı"yı "i" okuyor (PaddleOCR-VL) ya da yanlış yazılmış kelimeyi kafasından düzeltiyor (Magibu Melez).
Bozuk yazılar modele tahmin etmeyi değil bakmayı öğretir.
"""

from __future__ import annotations

import io
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from ..data.text_render import fonts, pick_font, small_caps
from ..data.text_scene import split_lines
from ..data.turkce import TURLER, phrase, upper

TWIN = {"ı": "i", "i": "ı", "I": "İ", "İ": "I", "ş": "s", "s": "ş", "Ş": "S", "S": "Ş", "ğ": "g", "g": "ğ", "Ğ": "G", "G": "Ğ", "ç": "c", "c": "ç",
        "Ç": "C", "C": "Ç", "ö": "o", "o": "ö", "Ö": "O", "O": "Ö", "ü": "u", "u": "ü", "Ü": "U", "U": "Ü"}
FOREIGN = "äåéèñõîâûĭīïșțżøœæßķŗļģ"  # üretici modeller uyduruyor; doğru sayılmasın
ALMOST = {"İ": "ÏĬĪÍ", "i": "ïĭīí", "ı": "ĭī", "ş": "ș", "ğ": "ĝģ", "ü": "ûů", "ö": "ôõ", "k": "ķ", "r": "ŗ", "g": "ģ"}  # ilk bakışta Türkçe harf sanılan
VOWEL, CONS = "aıoueiöü" * 3 + "ıiı", "bcçdfgğhjklmnprsştvyzşğç"


def corrupt(t: str, rng: random.Random) -> str:
    """1-3 küçük bozma: nokta ya da kuyruk değişir, harf düşer, ikilenir, yer değiştirir."""
    s = list(t)
    for _ in range(rng.choice([1, 1, 1, 2, 3])):
        twins = [i for i, ch in enumerate(s) if ch in TWIN]
        r = rng.random()
        i = rng.randrange(len(s))
        near = [i for i, ch in enumerate(s) if ch in ALMOST]
        if near and r < 0.15:
            i = rng.choice(near)
            s[i] = rng.choice(ALMOST[s[i]])
        elif twins and r < 0.7:
            i = rng.choice(twins)
            s[i] = TWIN[s[i]]
        elif r < 0.78 and len(s) > 3:
            s.pop(i)
        elif r < 0.86:
            s.insert(i, s[i])
        elif r < 0.93 and i + 1 < len(s):
            s[i], s[i + 1] = s[i + 1], s[i]
        elif s[i].isalpha():
            s[i] = rng.choice(FOREIGN)
    return " ".join("".join(s).split()) or t


def pseudo(rng: random.Random) -> str:
    """Anlamsız ama okunur hece dizisi: sözlükten tahmin edilemez."""
    w = []
    for _ in range(rng.choice([1, 1, 2, 2, 3])):
        x = "".join(rng.choice(CONS) * (rng.random() < 0.85) + rng.choice(VOWEL) + rng.choice(CONS) * (rng.random() < 0.4) for _ in range(rng.randint(1, 4)))
        w.append(x[:1].replace("i", "İ").upper() + x[1:] if rng.random() < 0.5 else x)
    return " ".join(w)


def text(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.25:
        t = pseudo(rng)
    else:
        t = phrase(rng.choice(sorted(TURLER)), rng, 0)
        t = corrupt(t, rng) if r < 0.65 else t
    return upper(t) if rng.random() < 0.25 else t


@lru_cache(maxsize=64)
def _texture(path: str) -> Image.Image:
    im = Image.open(path).convert("RGB")
    im.thumbnail((1200, 1200))
    return im


def background(size: tuple[int, int], rng: random.Random, textures: list[str]) -> Image.Image:
    w, h = size
    r = rng.random()
    if textures and r < 0.6:
        t = _texture(rng.choice(textures))
        k = rng.uniform(0.35, 1.0)
        cw, ch = int(min(t.width, w * k)), int(min(t.height, h * k))
        x, y = rng.randint(0, t.width - cw), rng.randint(0, t.height - ch)
        im = t.crop((x, y, x + cw, y + ch)).resize(size)
        return ImageEnhance.Brightness(im).enhance(rng.uniform(0.35, 1.4))
    a, b = (tuple(rng.randint(0, 255) for _ in range(3)) for _ in range(2))
    if r < 0.8:
        return Image.new("RGB", size, a)
    g = Image.linear_gradient("L").rotate(rng.choice([0, 90, 180, 270])).resize(size)
    return Image.composite(Image.new("RGB", size, a), Image.new("RGB", size, b), g)


def _warp(im: Image.Image, rng: random.Random, k: float) -> Image.Image:
    """Hafif perspektif; `im` RGBA."""
    w, h = im.size
    q = [(rng.uniform(0, k) * w, rng.uniform(0, k) * h), (w - rng.uniform(0, k) * w, rng.uniform(0, k) * h),
         (w - rng.uniform(0, k) * w, h - rng.uniform(0, k) * h), (rng.uniform(0, k) * w, h - rng.uniform(0, k) * h)]
    m, y = [], []
    for (x, z), (u, v) in zip(q, [(0, 0), (w, 0), (w, h), (0, h)], strict=True):
        m += [[x, z, 1, 0, 0, 0, -u * x, -u * z], [0, 0, 0, x, z, 1, -v * x, -v * z]]
        y += [u, v]
    return im.transform(im.size, Image.Transform.PERSPECTIVE, np.linalg.solve(np.array(m, float), np.array(y, float)).tolist(), Image.Resampling.BICUBIC)


def sample(rng: random.Random, textures: list[str]) -> tuple[Image.Image, str]:
    """(görsel, satır satır yazı)."""
    size = rng.choice([(768, 768), (640, 640), (768, 576), (576, 768), (896, 640)])
    im = background(size, rng, textures)
    t, font = text(rng), pick_font(rng)
    if small_caps(font):
        t = upper(t)
    lines = split_lines(t, rng.choice([1, 1, 2, 2, 3, 4]))
    w, h = size
    layer = Image.new("L", size, 0)
    d = ImageDraw.Draw(layer)
    bw, bh, px = w * rng.uniform(0.45, 0.92), h * rng.uniform(0.2, 0.85), 260
    while px > 20:
        f = ImageFont.truetype(font, px)
        b = d.multiline_textbbox((0, 0), "\n".join(lines), font=f, align="center", spacing=px // 5)
        if b[2] - b[0] <= bw and b[3] - b[1] <= bh:
            break
        px = int(px * 0.92)
    x, y = rng.uniform(0.03 * w, max(0.03 * w, w * 0.97 - (b[2] - b[0]))) - b[0], rng.uniform(0.03 * h, max(0.03 * h, h * 0.97 - (b[3] - b[1]))) - b[1]
    d.multiline_text((x, y), "\n".join(lines), font=f, fill=255, align=rng.choice(["center", "center", "left"]), spacing=px // 5)
    if rng.random() < 0.25:  # yalnız dış çizgi (neon) ya da kalınlaştırma
        fat = layer.filter(ImageFilter.MaxFilter(rng.choice([3, 5, 7])))
        layer = fat if px < 60 or rng.random() < 0.5 else ImageChops.subtract(fat, layer.filter(ImageFilter.MinFilter(3)))

    box = im.crop(tuple(int(v) for v in (max(0, x + b[0]), max(0, y + b[1]), min(w, x + b[2]), min(h, y + b[3])))).resize((1, 1), Image.Resampling.BOX)
    if rng.random() < 0.4:  # levha
        c = tuple(rng.randint(0, 255) for _ in range(3))
        m = rng.uniform(0.15, 0.5) * px
        plate = Image.new("RGBA", size, (*c, 0))
        ImageDraw.Draw(plate).rounded_rectangle([x + b[0] - m, y + b[1] - m, x + b[2] + m, y + b[3] + m], radius=rng.uniform(0, m), fill=(*c, 255),
                                                outline=(*(rng.randint(0, 255) for _ in range(3)), 255) if rng.random() < 0.4 else None, width=max(2, px // 14))
        box = Image.new("RGB", (1, 1), c)
    else:
        plate = Image.new("RGBA", size, (0, 0, 0, 0))
    lum = sum(v * k for v, k in zip(box.getpixel((0, 0)), (0.3, 0.59, 0.11), strict=True))
    while True:
        ink = tuple(rng.randint(0, 255) for _ in range(3)) if rng.random() < 0.6 else rng.choice([(250, 250, 245), (15, 15, 18)])
        if abs(sum(v * k for v, k in zip(ink, (0.3, 0.59, 0.11), strict=True)) - lum) > 70:
            break
    if rng.random() < 0.35:  # gölge ya da ışıma
        off = int(px * rng.uniform(0.02, 0.08))
        halo = ImageChops.offset(layer, off, off).filter(ImageFilter.GaussianBlur(px * rng.uniform(0.01, 0.12)))
        tint = ink if rng.random() < 0.4 else (0, 0, 0)
        plate.alpha_composite(Image.merge("RGBA", (*(Image.new("L", size, v) for v in tint), halo.point(lambda v: int(v * 0.7)))))
    plate.alpha_composite(Image.merge("RGBA", (*(Image.new("L", size, v) for v in ink), layer)))
    if rng.random() < 0.7:
        plate = _warp(plate.rotate(rng.gauss(0, 4), Image.Resampling.BICUBIC), rng, rng.uniform(0.02, 0.16))
    im.paste(plate, mask=plate.getchannel("A"))
    if rng.random() < 0.5:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, max(0.5, px / 45))))
    if rng.random() < 0.4:
        n = Image.effect_noise(size, rng.uniform(5, 30))
        im = ImageChops.add(im, Image.merge("RGB", (n, n, n)), 1, -128)
    if rng.random() < 0.6:
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=rng.randint(35, 92))
        im = Image.open(buf).convert("RGB")
    return im, "\n".join(lines)


def texture_files(root: str | Path = "data/sahne") -> list[str]:
    return sorted(str(p) for p in Path(root).glob("*_diff.jpg"))


def check_fonts() -> int:
    return len(fonts())
