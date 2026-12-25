"""Tek kayıt biçimi, değişmez train/val ayrımı ve tekrar ayıklama."""

from __future__ import annotations

import hashlib
import json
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
