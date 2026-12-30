"""Fotoğrafa bakarak çizme: aynı yerin iki farklı fotoğrafı. Model birine bakar, ötekini tarifinden çizer (docs/fotografa-bakma.md)."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image

from .data.manifest import read

# Tek bir gerçek yapı ya da yer olan konular: "lahmacun" gibi her karesi başka şey olanlar girmez
YERLER = """Galata Köprüsü|Boğaziçi Köprüsü|Anıtkabir|İshak Paşa Sarayı|Varda Köprüsü|Salda Gölü|Kaputaş Plajı|Ağrı Dağı|Bodrum Kalesi|Hasankeyf|
Çanakkale Şehitler Abidesi|1915 Çanakkale Köprüsü|Yerebatan Sarnıcı|Ortaköy Camii|Pamukkale travertenleri|Efes'teki Celsus Kütüphanesi|Galata Kulesi|
Ayasofya|Süleymaniye Camii|Sultanahmet Camii|Selimiye Camii|Dolmabahçe Sarayı|Rumeli Hisarı|Haydarpaşa Garı|Nemrut Dağı heykelleri|Göbeklitepe|
Kapalıçarşı|Mısır Çarşısı|Safranbolu|Amasya evleri|Harran evleri|Odunpazarı evleri|Cumalıkızık|Balat evleri|Mardin taş evleri|Kapadokya|Uzungöl|Boğaz yalısı|
İstanbul vapuru|İstiklal Caddesi tramvayı|Topkapı Sarayı""".replace("\n", "").split("|")
SINAV = ["Malabadi Köprüsü", "İzmir Saat Kulesi", "Kız Kulesi", "Sümela Manastırı"]  # eğitime hiç girmez: bilmediği yeri çizebiliyor mu
ONEK = ["Fotoğraftaki yere bakarak çiz: ", "Draw the place in the photo: "]


def _yazilar(yol: Path, dil: str) -> dict[str, list[str]]:
    if not yol.exists():
        return {}
    with open(yol, encoding="utf-8") as f:
        return {r["id"]: r[dil] for r in map(json.loads, f) if r.get(dil)}


def uzaklik(a: str, b: str) -> int:
    return (int(a or "0", 16) ^ int(b or "0", 16)).bit_count()


class Yerler:
    def __init__(self, kok: str | Path, en_az_puan: float = 4.6, fark: int = 14):
        kok = Path(kok)
        self.kok, self.fark = kok, fark
        tr, en = _yazilar(kok / "captions.jsonl", "tr"), _yazilar(kok / "ingilizce.jsonl", "en")
        with open(kok / "puan.jsonl", encoding="utf-8") as f:
            puan = {r["id"]: r["begeni"] for r in map(json.loads, f)}
        g = defaultdict(list)
        for r in read(kok / "manifest.jsonl"):
            ad = r.tr[0].replace(" fotoğrafı", "")
            if r.source in ("commons", "commons_ara") and ad in YERLER and puan.get(r.id, 0) >= en_az_puan and (kok / r.image).exists():
                g[ad].append((r.image, r.phash, (tr.get(r.id) or r.tr[1:] or r.tr)[0], (r.en + en.get(r.id, []) or [""])[0]))
        self.g = {k: v for k, v in g.items() if len(v) >= 8}
        if not self.g:
            raise RuntimeError("fotoğraf çifti yok")
        self.ad = sorted(self.g)

    def cift(self, rng: random.Random, boy: int) -> dict:
        ad = rng.choice(self.ad)  # her yer eşit payda
        while True:
            a, b = rng.sample(self.g[ad], 2)
            if uzaklik(a[1], b[1]) >= self.fark:  # art arda çekilmiş aynı kare kopyalamayı öğretir
                break
            if rng.random() < 0.02:
                ad = rng.choice(self.ad)
        tarif = f"{b[3].rstrip('.')}. {b[2]}" if b[3] else b[2]
        if ad.casefold() not in tarif.casefold():
            tarif = f"{ad}. {tarif}"
        return {"once": kare(self.kok / a[0], boy, rng), "sonra": kare(self.kok / b[0], boy), "komut": rng.choice(ONEK) + tarif}


def kare(yol: Path, boy: int, rng: random.Random | None = None) -> Image.Image:
    """Ortadan kare kırpar; bakılan fotoğrafta yer ve ölçek biraz oynar ki model yerleşimi değil biçimi alsın."""
    with Image.open(yol) as im:
        im = im.convert("RGB")
    s = min(im.size) * (rng.uniform(0.8, 1) if rng else 1)
    p, q = (rng.random(), rng.random()) if rng else (0.5, 0.5)
    x, y = (im.width - s) * p, (im.height - s) * q
    return im.resize((boy, boy), Image.Resampling.LANCZOS, box=(x, y, x + s, y + s))
