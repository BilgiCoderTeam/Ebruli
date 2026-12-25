"""Doğru yazılmış Türkçe metin görselleri. Modeller ı/i, İ/I, ğ ve ş'yi karıştırır; hedef bunu düzeltmek."""

from __future__ import annotations

import random
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_DIRS = ["/usr/share/fonts", str(Path.home() / ".fonts"), "data/fonts"]
CHECK = "ıİğĞşŞçÇöÖüÜâ"
WORDS = """ışık çığ ığdır İstanbul İzmir Iğdır Kadıköy Beşiktaş Eskişehir Şanlıurfa Diyarbakır Muğla Çanakkale Gümüşhane
yağmur çiçek güneş gökyüzü kış ılık şeker çikolata börek köfte simit çay kahve kitapçı eczane fırın kırtasiye müze
sinema tiyatro üniversite öğretmen öğrenci yazılım bilişim özgürlük barış dostluk sağlık mutluluk ağaç dağ göl ırmak
kapalı açık giriş çıkış indirim fırsat yeni ücretsiz hoş geldiniz teşekkürler dikkat yangın sığınak ışıklar""".split()
PHRASES = [
    "Hoş geldiniz", "Günaydın Türkiye", "Çıkış kapısı", "Dikkat, kaygan zemin", "Yağmurlu bir gün", "İyi ki doğdun",
    "Işıkları kapatın", "Şehir müzesi", "Taze ekmek çıktı", "Büyük yaz indirimi", "Kütüphane sessizliktir",
    "Yarın güneşli olacak", "Ağaç dik, geleceği yeşert", "Üçüncü kat, sağdan ikinci", "Bugün kapalıyız",
    "Kırmızı ışıkta dur", "Çocuk oyun alanı", "Sıcak çorba bulunur", "Öğrenciye özel fırsat", "Gökyüzüne bak",
]
COLORS = {
    "beyaz": "#f7f5f0", "siyah": "#141414", "kırmızı": "#c8102e", "lacivert": "#14284b", "sarı": "#f2c230",
    "yeşil": "#1f6b45", "turkuaz": "#1aa6a6", "turuncu": "#e2711d", "mor": "#5b3a8c",
}
TEMPLATES = [
    '{bg} zemin üzerine {fg} harflerle "{t}" yazısı', 'Üzerinde "{t}" yazan {bg} bir afiş, yazı rengi {fg}',
    '{bg} arka planda ortalanmış {fg} "{t}" metni', '"{t}" yazılı {bg} tabela, {fg} harfler',
]


@lru_cache(maxsize=1)
def fonts() -> tuple[str, ...]:
    """Yalnız bütün Türkçe harfleri gerçekten çizen yazı tipleri: eksik harf kutu olarak çizilir ve veriyi bozar."""
    ok = []
    for d in FONT_DIRS:
        for p in sorted(Path(d).rglob("*.[to]tf")) if Path(d).is_dir() else []:
            try:
                f = ImageFont.truetype(str(p), 40)
                missing = bytes(f.getmask("\U0010fffe"))
                masks = [bytes(f.getmask(c)) for c in CHECK]
            except (OSError, ValueError):
                continue
            if all(m and m != missing for m in masks) and len(set(masks)) == len(CHECK):
                ok.append(str(p))
    return tuple(ok)


def pick_font(rng: random.Random) -> str:
    """Önce aile: çok ağırlıklı bir aile (DejaVu) veriyi doldurmasın."""
    fam: dict[str, list[str]] = {}
    for f in fonts():
        n = Path(f).stem.split("-")[0]
        fam.setdefault("DejaVu" if n.startswith("DejaVu") else n, []).append(f)
    return rng.choice(fam[rng.choice(sorted(fam))])


def _lum(h: str) -> float:
    return sum(int(h[i : i + 2], 16) * k for i, k in ((1, 0.299), (3, 0.587), (5, 0.114)))


def _wrap(t: str, n: int) -> list[str]:
    out = [""]
    for w in t.split():
        if out[-1] and len(out[-1]) + len(w) + 1 > n:
            out.append(w)
        else:
            out[-1] = f"{out[-1]} {w}".strip()
    return out


def render(text: str, font: str, bg: str, fg: str, size: tuple[int, int], rng: random.Random) -> Image.Image:
    w, h = size
    img = Image.new("RGB", size, bg)
    d = ImageDraw.Draw(img)
    lines = _wrap(text, rng.choice([12, 16, 22]))
    px = h // 3
    while px > 16:
        f = ImageFont.truetype(font, px)
        b = d.multiline_textbbox((0, 0), "\n".join(lines), font=f, align="center", spacing=px // 4)
        if b[2] - b[0] <= w * 0.86 and b[3] - b[1] <= h * 0.8:
            break
        px = int(px * 0.9)
    x, y = (w - (b[2] - b[0])) / 2 - b[0], (h - (b[3] - b[1])) / 2 - b[1]
    d.multiline_text((x, y), "\n".join(lines), font=f, fill=fg, align="center", spacing=px // 4)
    return img


def samples(seed: int = 0) -> Iterator:
    from .sources import Raw

    if not fonts():
        raise RuntimeError("Türkçe harfleri tam yazı tipi yok: fonts-dejavu / fonts-noto kurun ya da data/fonts'a koyun")
    rng = random.Random(seed)
    i = 0
    while True:
        t = rng.choice(PHRASES) if rng.random() < 0.6 else " ".join(rng.sample(WORDS, rng.randint(1, 3)))
        if rng.random() < 0.2:
            t = t.replace("i", "İ").replace("ı", "I").upper()  # Python'un upper'ı i → I yapar
        bg, fg = rng.sample(sorted(COLORS), 2)
        if abs(_lum(COLORS[bg]) - _lum(COLORS[fg])) < 90:
            continue
        size = rng.choice([(1024, 1024), (1280, 832), (832, 1280), (1344, 768)])
        img = render(t, pick_font(rng), COLORS[bg], COLORS[fg], size, rng)
        caps = [c.format(bg=bg, fg=fg, t=t) for c in rng.sample(TEMPLATES, 2)]
        caps = [c[0].replace("i", "İ").upper() + c[1:] for c in caps]
        yield Raw(f"{seed}-{i}", caps, image=img, license="üretildi", commercial=True, group=f"text:{t.lower()}")
        i += 1
