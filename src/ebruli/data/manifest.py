"""Tek kayıt biçimi, değişmez train/val ayrımı ve tekrar ayıklama."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

from PIL import Image

VAL_PERCENT = 2


@dataclass
class Record:
    id: str
    source: str
    image: str  # data köküne göre yol
    width: int
    height: int
    tr: list[str]
    en: list[str] = field(default_factory=list)
    license: str = "unknown"
    commercial: bool = False
    attribution: str = ""
    phash: str = ""
    group: str = ""  # aynı grubun kayıtları aynı tarafa düşer (ör. aynı sentetik cümle)

    @property
    def split(self) -> str:
        return split_of(self.group or self.id)


def split_of(key: str) -> str:
    """Kimlikten türer: veri büyüse de bir örnek train'den val'e geçmez."""
    return "val" if int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 100 < VAL_PERCENT else "train"


def read(path: str | Path) -> Iterator[Record]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield Record(**json.loads(line))


# PD12M'nin yarısından çoğu fotoğraf değil: 10.000 görselin 2.722'si siyah-beyaz, 2.302'sinde yazı var, 1.600'ü çizim ya da tablo
NOT_PHOTO = re.compile(
    r"\b(black[- ]and[- ]white|monochrome|gr[ae]yscale|sepia|vintage|old photo\w*|drawings?|paintings?|painted|sketch\w*|engravings?|etchings?|illustrat\w+|"
    r"lithographs?|woodcuts?|cartoons?|collages?|maps?|manuscripts?|documents?|books?|pages?|postcards?|stamps?|posters?|logos?|diagrams?|texts?|written|"
    r"prints?|graphics?|artworks?|render\w*|newspapers?|magazines?|certificates?|advert\w*|coins?|watermarks?|screenshots?)\b", re.I)


def select(data) -> list[Record]:
    """Eğitime girecek kayıtlar: ağırlığı 0 olan, lisansı uymayan ve sınırı aşanlar dışarıda. `data`: Config.data.

    Latent hazırlığı da bunu kullanır: 1024 px'te kullanılmayacak görsele GPU saati ve disk harcanmasın.
    """
    rows = [r for r in read(data.manifest) if data.weights.get(r.source, 1.0) > 0 and (r.commercial or not data.commercial_only)]
    if data.photos_only:
        rows = [r for r in rows if r.source != "pd12m_tr" or not any(NOT_PHOTO.search(t) for t in r.en)]
    rows = [r for r in rows if min(r.width, r.height) >= data.short_side]
    if not data.limits:
        return rows
    by: dict[str, list[Record]] = {}
    for r in rows:
        by.setdefault(r.source, []).append(r)
    keep = set()
    for src, rs in by.items():
        rs.sort(key=lambda r: hashlib.sha256(r.id.encode()).digest())
        keep |= {r.id for r in rs[: data.limits.get(src, len(rs))]}
    return [r for r in rows if r.id in keep]


def append(path: str | Path, records: Iterable[Record]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
            n += 1
    return n


def dhash(img: Image.Image, size: int = 8) -> str:
    """64 bit fark özeti: yeniden boyutlandırılmış ya da sıkıştırılmış kopyada aynı kalır."""
    g = img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS).tobytes()
    bits = 0
    for y in range(size):
        for x in range(size):
            i = y * (size + 1) + x
            bits = bits << 1 | (g[i] > g[i + 1])
    return f"{bits:016x}"


class Deduper:
    """Hamming ≤ 3 olanları kopya sayar. 4 banttan en az biri birebir tutar (güvercin yuvası), tam tarama gerekmez."""

    def __init__(self, distance: int = 3):
        if distance > 3:
            raise ValueError("4 bantla en çok 3 bit fark yakalanır")
        self.distance = distance
        self.bands: list[dict[int, list[int]]] = [{} for _ in range(4)]

    def seen(self, h: str) -> bool:
        v = int(h, 16)
        keys = [(v >> (16 * i)) & 0xFFFF for i in range(4)]
        for band, k in zip(self.bands, keys, strict=True):
            if any((v ^ o).bit_count() <= self.distance for o in band.get(k, ())):
                return True
        for band, k in zip(self.bands, keys, strict=True):
            band.setdefault(k, []).append(v)
        return False
