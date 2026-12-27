"""Görsellere Türkçe açıklama yazdırır: Magibu Melez, OpenAI uyumlu yerel sunucu (vLLM). Çıktı `data/captions.jsonl`: {"id", "tr": [...]}.

    python -m ebruli.data.caption --source commons --out data/captions.jsonl --limit 20     # deneme: elle oku
    python -m ebruli.data.caption --source commons --out data/captions.jsonl --workers 64   # tamamı; yarıda kalırsa sürer

Görselin konusu (Wikimedia kategorisi) modele ipucu olarak verilir: "fincan" yerine "cezve" desin. `dataset.py` bu açıklamaları
manifest'tekilerin önüne koyar.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import time
import urllib.request
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from ..prompt.pairs import BANNED, _stems, tidy
from .manifest import Record, read
from .turkce import capital

SYSTEM = (
    "Görsel üreten bir model için Türkçe açıklama yazıyorsun. Tam iki satır yaz, etiket koyma, başka hiçbir şey yazma:\n"
    "1. satır: 2-3 cümle; nesnelerin adı, renkleri, malzemesi, deseni, konumu ve ışık.\n2. satır: aynı şey için 2-6 kelimelik istem, cümle değil.\n"
    "Yalnız gördüğünü yaz: his, yorum, tarih bilgisi, tahmin yok; 'görüntü', 'görsel' deme. "
    "Okunabilen bir yazı varsa çevirmeden, harfi harfine tırnak içinde yaz; okunmuyorsa söz etme. Yalnız Türkçe harfler kullan."
)
ASK = "Arşivdeki konu: {konu}. Görselde gerçekten varsa bu adı kullan, yoksa gördüğünü yaz. Konu adı görselde yazan bir metin değildir, tırnağa alma."
SIDE, SOFT = 768, 280  # gönderilen en uzun kenar ve görselin token sayısı. 560 token: 2,3 yerine 1,5 görsel/sn, fark küçük
# Model ara sıra Korece ya da Tamilce bir hece karıştırıyor
FOREIGN = re.compile(r"[^\W\d_a-zA-ZçğıöşüÇĞİÖŞÜâîûÂÎÛéèáóñäßÄ]")


def clean(line: str, konu: str) -> str:
    """Konuyu tırnak içinde yazınca görselde o yazı varmış gibi oluyor: tırnağı kaldır. Modelin bozuk yazdığı kelime de düzeltilir."""
    line = re.sub(r'"([^"]+)"', lambda m: m[1] if konu and _stems(m[1]) <= _stems(konu) and not m[1].isupper() else m[0], line)
    return " ".join(line.split()).replace("aydınıt", "aydınlat").replace("ışıkdan", "ışıktan")


def topic(r: Record) -> str:
    """`commons` kayıtlarında ilk açıklama "{konu} fotoğrafı" kalıbındadır."""
    return re.sub(r" fotoğrafı$", "", r.tr[0])


def data_url(path: Path, side: int = SIDE) -> str:
    im = Image.open(path).convert("RGB")
    im.thumbnail((side, side))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def melez(url: str, timeout: float = 300) -> Callable[[Path, str, float], str]:
    def ask(path: Path, konu: str, temperature: float) -> str:
        body = {
            "model": "magibu-melez",
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(path)}}, {"type": "text", "text": ASK.format(konu=konu)}]},
            ],
            "temperature": temperature,
            "top_p": 0.95,
            "top_k": 64,
            "max_tokens": 400,
            "chat_template_kwargs": {"enable_thinking": False},
            "mm_processor_kwargs": {"max_soft_tokens": SOFT},
        }
        req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)["choices"][0]["message"]["content"]

    return ask


def parse(text: str, konu: str = "") -> tuple[list[str], str]:
    """([uzun, kısa], atılma nedeni). İlki en ayrıntılısı: doğrulama hep onu kullanır.

    JSON istenmez: şemaya bağlanınca model tırnaklı yazıda takılıp boşluk üretiyordu (60 görselin 18'i).
    """
    lines = [re.sub(r"^((\d\. satır|uzun|kısa|istem)\s*:|\d\.)\s*", "", clean(x, konu), flags=re.I) for x in text.splitlines()]
    lines = [x for x in lines if x]
    if len(lines) != 2:
        return [], "satır"
    if any(FOREIGN.search(x) for x in lines):
        return [], "yabancı_harf"
    # Yalnız bozuk cümle atılır. Tırnaklı yazı burada serbest: görseldeki gerçek yazıdır
    long = " ".join(s for s in re.split(r"(?<=[.!?])\s+", capital(lines[0])) if not BANNED.search(s))
    if not 50 <= len(long) <= 900:
        return [], "uzun_boy"
    short = tidy(lines[1].rstrip("."), "")[0]
    if not 3 <= len(short) <= 80 or BANNED.search(short):
        return [], "kısa"
    # Adını kısa istemde söyleyip uzunda unutuyor: "Antik taş sütunlar…" → "Celsus Kütüphanesi. Antik taş sütunlar…"
    if konu and _stems(konu) <= _stems(short) and not _stems(konu) <= _stems(long):
        long = f"{capital(konu)}. {long}"
    return [long, short], ""


def build(
    rows: list[Record], root: Path, out: Path, ask: Callable[[Path, str, float], str], workers: int = 48, name: Callable[[Record], str] = topic
) -> Counter:
    done = {json.loads(x)["id"] for x in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    stats: Counter = Counter(var=len(done))
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def one(r: Record) -> dict:
        tr, why = [], ""
        for temperature in (0.3, 0.5):
            tr, why = parse(ask(root / r.image, name(r), temperature), name(r))
            if not why:
                break
        return {"id": r.id, "tr": tr, **({"red": why} if why else {})}

    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as pool:
        for i, row in enumerate(pool.map(one, [r for r in rows if r.id not in done]), 1):
            stats[f"atıldı_{row['red']}" if "red" in row else "eklendi"] += 1
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i % 100 == 0:
                print(f"{i} görsel, {i / (time.time() - t0):.1f} görsel/sn, {dict(stats)}", flush=True)
    return stats


def load(path: str | Path, lang: str = "tr") -> dict[str, list[str]]:
    if not Path(path).exists():
        return {}
    rows = map(json.loads, Path(path).read_text(encoding="utf-8").splitlines())
    return {r["id"]: r[lang] for r in rows if r.get(lang)}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Magibu Melez ile Türkçe görsel açıklaması")
    p.add_argument("--manifest", default="data/manifest.jsonl")
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--source", default="commons")
    p.add_argument("--out", type=Path, default=Path("data/captions.jsonl"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    a = p.parse_args(argv)
    rows = [r for r in read(a.manifest) if r.source == a.source]
    # Deneme her konudan örnek görsün: kayıtlar kategori sırasında
    rows = rows[:: max(1, len(rows) // a.limit)][: a.limit] if a.limit else rows
    print(dict(build(rows, a.root, a.out, melez(a.url), a.workers)), flush=True)


if __name__ == "__main__":
    main()
