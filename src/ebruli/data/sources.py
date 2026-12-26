"""Veri kaynakları. Her biri ham örnek üretir; indirme, süzme ve kopya ayıklama collect.py'de ortaktır.

`commercial`: görselin VE açıklamanın lisansı ticari kullanıma açıkça izin veriyor mu? Emin değilsek False.
"""

from __future__ import annotations

import html
import os
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

# İstekte kişisel ya da proje bilgisi gitmez. Wikimedia iletişim adresi ister: EBRULI_USER_AGENT ile verilir.
USER_AGENT = os.environ.get("EBRULI_USER_AGENT", "dataset-builder/0.1")


@dataclass
class Raw:
    id: str
    tr: list[str]
    en: list[str] = field(default_factory=list)
    url: str = ""
    image: Any = None  # PIL görseli (veri setinin içindeyse)
    license: str = "unknown"
    commercial: bool = False
    attribution: str = ""
    group: str = ""


def _stream(repo: str, split: str, seed: int, config: str | None = None, buffer: int = 2000):
    from datasets import load_dataset

    ds = load_dataset(repo, config, split=split, streaming=True)
    return ds.shuffle(seed=seed, buffer_size=buffer)


def pd12m_tr(seed: int = 0) -> Iterator[Raw]:
    """12,2 M kamu malı / CC0 görsel. Türkçe açıklama makine çevirisi; ana kaynak."""
    for r in _stream("umarigan/PD12M-Turkish", "train", seed, buffer=20_000):
        yield Raw(r["id"], [r["text"]], [r["caption"]], url=r["url"], license=r["license"],
                  commercial=True, attribution=r["source"] or "")


def _itu(split: str, seed: int) -> Iterator[Raw]:
    for r in _stream("ituperceptron/image-captioning-turkish", split, seed, buffer=500):
        if not r["text"]:  # yalnız soru-cevap taşıyan satırlar
            continue
        yield Raw(f"{split}-{r['image_id']}", [r["text"]], image=r["image"], license="apache-2.0 (açıklama)")


def itu_long(seed: int = 0) -> Iterator[Raw]:
    """Uzun, ayrıntılı Türkçe açıklama (gpt-4.1-mini). Görseller SA-1B kökenli: yalnız araştırma."""
    yield from _itu("long_captions", seed)


def itu_short(seed: int = 0) -> Iterator[Raw]:
    """Kısa Türkçe açıklama. Görsellerin kökeni kartta tek tek belirtilmiyor: yalnız araştırma."""
    yield from _itu("short_captions", seed)


# Türk kültürü: kategori → Türkçe konu. Adlar 26 Aralık 2026'da API'den doğrulandı (boş ya da olmayan kategori yok).
COMMONS = {
    "Ebru": "ebru sanatı", "İznik ceramics": "İznik çinisi", "Ceramics in İznik Museum": "İznik seramiği",
    "Tiles in Topkapı Palace": "Topkapı Sarayı çinileri", "Anatolian rugs and carpets": "Anadolu halısı",
    "Hereke carpets": "Hereke halısı", "Ushak carpets": "Uşak halısı", "Kilims": "kilim",
    "Ottoman miniatures": "Osmanlı minyatürü", "Ottoman calligraphy in the Sakıp Sabancı Müzesi": "Osmanlı hat sanatı",
    "Karagöz and Hacivat": "Karagöz ve Hacivat gölge oyunu", "Whirling dervishes": "semazenler",
    "Turkish coffee": "Türk kahvesi", "Baklava": "baklava", "Mantı of Turkey": "mantı", "Döner kebab": "döner",
    "Lahmacun": "lahmacun", "Simit": "simit", "Kebabs of Turkey": "kebap",
    "Houses in Safranbolu": "Safranbolu evi", "Safranbolu": "Safranbolu", "Bosphorus": "İstanbul Boğazı",
    "Ferries in Istanbul": "İstanbul vapuru", "Grand Bazaar, Istanbul": "Kapalıçarşı", "Exterior of Galata Tower": "Galata Kulesi",
    "Maiden's Tower": "Kız Kulesi", "Hagia Sophia": "Ayasofya", "Ortaköy Mosque": "Ortaköy Camii",
    "Cappadocia": "Kapadokya", "Ballooning near Göreme": "Göreme'de sıcak hava balonları", "Pamukkale": "Pamukkale travertenleri",
    "Library of Celsus": "Efes'teki Celsus Kütüphanesi", "Mount Nemrut": "Nemrut Dağı heykelleri", "Göbekli Tepe": "Göbeklitepe",
    "Sumela Monastery": "Sümela Manastırı", "Uzungöl": "Uzungöl", "Ölüdeniz, Fethiye": "Fethiye Ölüdeniz", "Lake Van": "Van Gölü",
    "Kangal Çoban Köpeği": "Kangal köpeği", "Van Kedisi": "Van kedisi",
}
OPEN_LICENSE = re.compile(r"^(cc0|public domain|pd|cc by(-sa)? \d)", re.I)


def commons(seed: int = 0, per_category: int = 150) -> Iterator[Raw]:
    """Wikimedia Commons'tan serbest lisanslı Türk kültürü görselleri. Atıf manifestte saklanır."""
    import requests

    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    strip = lambda x: re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", html.unescape(x or ""))).strip()  # noqa: E731
    for cat, konu in COMMONS.items():
        n = 0
        # Wikimedia özgün dosyayı otomatik indirmeye kapatıyor (429); yalnız gerçekten küçültülmüş sürüm alınır
        for thumb, below in ((1280, 1 << 30), (960, 1281)):
            q = {"action": "query", "format": "json", "generator": "categorymembers", "gcmtitle": f"Category:{cat}",
                 "gcmtype": "file", "gcmlimit": 50, "prop": "imageinfo", "iiprop": "url|size|extmetadata|mime",
                 "iiurlwidth": thumb, "iiextmetadatalanguage": "tr", "maxlag": 5}
            while n < per_category:
                resp = s.get("https://commons.wikimedia.org/w/api.php", params=q, timeout=30)
                resp.raise_for_status()
                j = resp.json()
                for p in j.get("query", {}).get("pages", {}).values():
                    ii = (p.get("imageinfo") or [{}])[0]
                    m = ii.get("extmetadata", {})
                    lic = m.get("LicenseShortName", {}).get("value", "")
                    if ii.get("mime") not in ("image/jpeg", "image/png") or not OPEN_LICENSE.match(lic) or not thumb < ii.get("width", 0) < below:
                        continue
                    n += 1
                    artist = strip(m.get("Artist", {}).get("value"))[:120]
                    yield Raw(str(p["pageid"]), [f"{konu} fotoğrafı", f"Türkiye'den {konu}"], url=ii["thumburl"], license=lic,
                              commercial=True, attribution=f"{artist} · {ii.get('descriptionurl', '')}")
                if "continue" not in j:
                    break
                q.update(j["continue"])


def text_tr(seed: int = 0) -> Iterator[Raw]:
    from .text_render import samples

    yield from samples(seed)


def yazi_sahne(seed: int = 0, root: str = "data/sahne_uretim") -> Iterator[Raw]:
    """`text_scene` ile üretilmiş gerçekçi yazı sahneleri (Blender, T4'te üretilip kopyalanır)."""
    import json
    from pathlib import Path

    from PIL import Image

    from .turkce import lower

    for f in sorted(Path(root).glob("kayit-*.jsonl")):
        for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()):
            if "hata" not in r and (g := Path(root) / f"{r['id']}.webp").exists():
                yield Raw(r["id"], r["tr"], image=Image.open(g), license="üretildi", commercial=True, group=f"text:{lower(r['yazi'])}")


SOURCES: dict[str, Callable[..., Iterator[Raw]]] = {
    "pd12m_tr": pd12m_tr, "itu_long": itu_long, "itu_short": itu_short,
    "commons": commons, "text_tr": text_tr, "yazi_sahne": yazi_sahne,
}
SYNTHETIC = {"text_tr", "yazi_sahne"}  # görsel özetiyle kopya aranmaz: düz zeminler benzer, ayrımı yazı sağlar
