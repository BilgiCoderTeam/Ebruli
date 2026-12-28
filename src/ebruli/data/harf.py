"""Harf çiftleri: aynı görsele bir doğru, bir de tek harfi değişmiş tarif. Eğitimde çalışırken üretilir, diskte yer tutmaz.

Olağan kayıpta harfin payı, yazının nereye ve hangi yazı tipiyle geleceği belirsizliğinin içinde kaybolur. İki tarif aynı görsel ve aynı
gürültüyle sınanınca o belirsizlik iki tarafta da aynıdır, geriye yalnız harf kalır (flow.pair_loss).

Yazıların yarısı bilerek bozuktur ve görselde de bozuk durur: yoksa model harfe değil "böyle kelime yok"a bakmayı öğrenir. Anlamsız heceler
de aynı işi görür: harfler ancak istemdeki ipucundan (dataset.spell) okunabilir. Görseller 2B'dir; yalnız yazının olduğu yer öğretilir.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageChops, ImageDraw, ImageFilter

from ..reader.data import TWIN, _texture, _warp, pseudo, texture_files
from .text_render import COLORS, _lum, pick_font, small_caps
from .text_scene import fit, split_lines
from .turkce import SINAV, TURLER, capital, lower, phrase, upper

SURFACE = {  # doku dosyasının başı → Türkçe, İngilizce
    "brick": ("tuğla duvar", "a brick wall"), "red_brick": ("tuğla duvar", "a brick wall"), "dark_brick": ("koyu tuğla duvar", "a dark brick wall"),
    "wood": ("ahşap yüzey", "a wooden surface"), "oak": ("ahşap yüzey", "a wooden surface"), "dark_wood": ("koyu ahşap yüzey", "a dark wooden surface"),
    "walnut": ("ceviz ahşap", "walnut wood"), "old_planks": ("eski ahşap", "old wooden planks"), "weathered": ("eskimiş ahşap", "weathered wood"),
    "white_planks": ("beyaz ahşap", "white wooden planks"), "painted_plaster": ("boyalı duvar", "a painted wall"),
    "white_plaster": ("beyaz duvar", "a white wall"),
    "yellow_plaster": ("sarı duvar", "a yellow wall"), "blue_plaster": ("mavi duvar", "a blue wall"), "concrete": ("beton duvar", "a concrete wall"),
    "marble": ("mermer", "marble"), "rough_linen": ("keten kumaş", "linen fabric"),
    "cotton": ("pamuklu kumaş", "cotton fabric"),
}
ENGLISH = {"beyaz": "white", "siyah": "black", "kırmızı": "red", "lacivert": "navy", "sarı": "yellow", "yeşil": "green", "turkuaz": "turquoise",
           "turuncu": "orange", "mor": "purple"}
SIZES = [(1024, 1024), (1024, 1024), (1120, 928), (928, 1120), (1248, 832), (864, 1216)]  # buckets(1024)'ün içinden: derleme yeni boy görmesin


def edit(t: str, rng: random.Random) -> str:
    """Tek harflik bozma: nokta ya da kuyruk, düşen, ikilenen ya da yer değiştiren harf. Modelin en sık yaptığı yanlışlar."""
    s = list(t)
    word = [i for i, ch in enumerate(s) if ch.isalpha()]
    twins = [i for i in word if s[i] in TWIN]
    swaps = [i for i in word if i + 1 < len(s) and s[i + 1].isalpha() and lower(s[i]) != lower(s[i + 1])]
    r = rng.random()
    if twins and r < 0.45:
        i = rng.choice(twins)
        s[i] = TWIN[s[i]]
    elif r < 0.65 and len(word) > 3:
        s.pop(rng.choice(word))
    elif r < 0.8 or not swaps:
        i = rng.choice(word)
        s.insert(i, lower(s[i]) if s[i:i + 1] != [upper(s[i])] or len(word) < 2 else s[i])
    else:
        i = rng.choice(swaps)
        s[i], s[i + 1] = s[i + 1], s[i]
    out = "".join(s)
    return out if out != t else t + s[-1]


def words(rng: random.Random) -> str:
    """Sözlükten ya da anlamsız hecelerden, en çok 24 harf. Sınavdaki yazılar yok."""
    while True:
        t = pseudo(rng) if rng.random() < 0.4 else phrase(rng.choice(sorted(TURLER)), rng, 0.15)
        if 3 <= len(t) <= 24 and '"' not in t and lower(t) not in SINAV:
            return t


def _lines(t: str, other: str, n: int) -> tuple[list[str], list[str]]:
    """İki yazıyı aynı kelimelerden böler: yalnız değişen harf ve sonrası yer değiştirsin."""
    a, w = split_lines(t, n), other.split()
    if len(w) != len(t.split()):
        return a, split_lines(other, len(a))
    b = []
    for x in a:
        k = len(x.split())
        b.append(" ".join(w[:k]))
        w = w[k:]
    return a, b


def _small(m: Image.Image, size: tuple[int, int]) -> torch.Tensor:
    m = m.filter(ImageFilter.MaxFilter(9)).resize((size[0] // 8, size[1] // 8), Image.Resampling.BOX)
    return torch.from_numpy((np.asarray(m, dtype=np.float32) > 8).astype(np.float32))


def picture(t: str, other: str, rng: random.Random, textures: list[str]) -> dict:
    """Temiz 2B görsel (gürültü, bulanıklık yok) ve tarifleri. `mask`: yazının yeri, `diff`: iki yazının ayrıldığı yer; latent boyunda."""
    size, font = rng.choice(SIZES), pick_font(rng)
    w, h = size
    fg, bg = rng.sample(sorted(COLORS), 2)
    named = [(p, k) for p in textures for k in SURFACE if Path(p).stem.startswith(k)]
    if named and rng.random() < 0.6:
        p, k = rng.choice(named)
        tex = _texture(p)
        c = rng.uniform(0.6, 1.0) * min(tex.width / w, tex.height / h)
        x, y = rng.uniform(0, tex.width - w * c), rng.uniform(0, tex.height - h * c)
        im = tex.resize(size, Image.Resampling.LANCZOS, box=(x, y, x + w * c, y + h * c))
        ground = SURFACE[k]
        lum = float(np.asarray(im.convert("L").resize((16, 16))).mean())
    else:
        im, ground, lum = Image.new("RGB", size, COLORS[bg]), (f"{bg} zemin", f"a {ENGLISH[bg]} background"), _lum(COLORS[bg])
    if abs(_lum(COLORS[fg]) - lum) < 90:
        fg = "beyaz" if lum < 128 else "siyah"
    n, bw, bh = rng.choice([1, 1, 2, 2, 3]), w * rng.uniform(0.55, 0.86), h * rng.uniform(0.2, 0.6)
    while True:  # harf en az 64 piksel: daha küçüğünde nokta latentte kaybolur
        lines, near = _lines(t, other, n)
        f, b, px = fit(ImageDraw.Draw(im), lines, font, bw, bh)
        if px >= 64 or n >= len(t.split()):
            break
        n += 1
    cx, top = w / 2 + rng.uniform(-0.04, 0.04) * w, (h - b[3] - b[1]) / 2 + rng.uniform(-0.12, 0.12) * h
    tilt, warp, bend = (rng.gauss(0, 2), rng.uniform(0.01, 0.07), rng.getrandbits(32)) if rng.random() < 0.5 else (0, 0, 0)

    def stamp(ls: list[str]) -> Image.Image:
        """Her satır `lines`taki satırla aynı yerden başlar."""
        m = Image.new("L", size, 0)
        d = ImageDraw.Draw(m)
        for i, (x, ref) in enumerate(zip(ls, lines, strict=True)):
            d.text((cx - f.getlength(ref) / 2, top + i * px * 1.25), x, font=f, fill=255)
        if warp:
            m = _warp(Image.merge("RGBA", (m, m, m, m)).rotate(tilt, Image.Resampling.BICUBIC), random.Random(bend), warp).getchannel("A")
        return m

    a = stamp(lines)
    diff = ImageChops.difference(a, stamp(near)).point(lambda v: 255 * (v > 90))
    if rng.random() < 0.35:
        off = max(2, px // 28)
        im.paste((0, 0, 0), mask=ImageChops.offset(a, off, off).filter(ImageFilter.GaussianBlur(off)).point(lambda v: v // 3))
    im.paste(Image.new("RGB", size, COLORS[fg]), mask=a)
    tr = rng.choice(['{g} üzerinde {c} harflerle "{t}" yazısı', '{g}, ortasında {c} harflerle "{t}" yazıyor']).format(g=ground[0], c=fg, t=t)
    en = rng.choice(['"{t}" written in {c} letters on {g}', 'The text "{t}" in {c} letters on {g}']).format(g=ground[1], c=ENGLISH[fg], t=t)
    mask, gap = _small(a, size), _small(diff, size)
    return {"image": im, "mask": mask, "diff": gap if gap.sum() >= 4 else mask, "tr": capital(tr), "en": en}


def pair(rng: random.Random, textures: list[str], english: float = 0.4) -> dict:
    """Görseldeki yazı doğru ya da bozuk olabilir; `caption` hep görseldekini, `neg` öbürünü söyler."""
    font_safe = words(rng)
    other = edit(font_safe, rng)
    t, neg = (font_safe, other) if rng.random() < 0.5 else (other, font_safe)
    state = rng.getstate()
    if small_caps(pick_font_like(rng)):  # bu yazı tipinde küçük harf büyük harf gibi çizilir: iki yazı da baştan büyük harf olsun
        t, neg = upper(t), upper(neg)
    rng.setstate(state)
    p = picture(t, neg, rng, textures)
    cap = p["en"] if rng.random() < english else p["tr"]
    px = torch.from_numpy(np.asarray(p["image"], dtype=np.float32)).permute(2, 0, 1) / 127.5 - 1
    return {"z": px, "caption": cap, "neg": cap.replace(f'"{t}"', f'"{neg}"'), "ref": p["en"], "source": "harf", "mask": p["mask"], "diff": p["diff"]}


def pick_font_like(rng: random.Random) -> str:
    """`picture`in seçeceği yazı tipi (aynı rastgele akıştan)."""
    rng.choice(SIZES)
    return pick_font(rng)


__all__ = ["edit", "pair", "picture", "texture_files", "words"]
