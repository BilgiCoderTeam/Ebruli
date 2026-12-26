"""Görsellere Türkçe açıklama yazdırır: Magibu Melez, OpenAI uyumlu yerel sunucu (vLLM). Çıktı `data/captions.jsonl`: {"id", "tr": [...]}.

    python -m ebruli.data.caption --source commons --out data/captions.jsonl --limit 20     # deneme: elle oku
    python -m ebruli.data.caption --source commons --out data/captions.jsonl --workers 48   # tamamı; yarıda kalırsa sürer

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

from ..prompt.pairs import BANNED, tidy
from .manifest import Record, read

SYSTEM = (
    "Görsel üreten bir model için Türkçe açıklama yazıyorsun. Yalnız JSON yaz: "
    '{"uzun":"...","orta":"...","kisa":"..."}\n'
    "uzun: 2-3 cümle; nesneler, renkler, malzeme, desen, konum, ışık, çekim açısı. orta: tek cümle. kisa: 2-6 kelime, cümle değil. "
    "Yalnız gördüğünü yaz: his, yorum, tarih bilgisi, tahmin yok; 'görüntü', 'görsel', 'gösteriyor' deme. "
    "Okunabilen bir yazı varsa çevirmeden, harfi harfine tırnak içinde yaz; okunmuyorsa söz etme."
)
ASK = 'Arşivdeki konu: "{konu}". Görselde gerçekten varsa bu adı kullan, yoksa gördüğünü yaz.'
SIDE = 1024  # modele giden en uzun kenar


def json_reply(*keys: str) -> dict:
    """Sunucu yanıtı bu anahtarlarla sınırlar: bozuk JSON çıkmaz."""
    schema = {"type": "object", "properties": {k: {"type": "string"} for k in keys}, "required": list(keys), "additionalProperties": False}
    return {"type": "json_schema", "json_schema": {"name": "yanit", "schema": schema}}


def topic(r: Record) -> str:
    """`commons` kayıtlarında ilk açıklama "{konu} fotoğrafı" kalıbındadır."""
    return re.sub(r" fotoğrafı$", "", r.tr[0])


def data_url(path: Path) -> str:
    im = Image.open(path).convert("RGB")
    im.thumbnail((SIDE, SIDE))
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
            "mm_processor_kwargs": {"max_soft_tokens": 560},  # varsayılan 280: küçük ayrıntı kaçıyor
            "response_format": json_reply("uzun", "orta", "kisa"),
        }
        req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)["choices"][0]["message"]["content"]

    return ask


def parse(text: str) -> tuple[list[str], str]:
    """(açıklamalar, atılma nedeni). İlki en ayrıntılısı: doğrulama hep onu kullanır."""
    try:
        j = json.loads(text[text.index("{") : text.rindex("}") + 1])
        long, mid, short = (" ".join(str(j[k]).split()) for k in ("uzun", "orta", "kisa"))
    except (ValueError, KeyError, TypeError):
        return [], "json"
    # Yalnız bozuk cümle atılır. Tırnaklı yazı burada serbest: görseldeki gerçek yazıdır
    long = " ".join(s for s in re.split(r"(?<=[.!?])\s+", long) if not BANNED.search(s))
    if not 50 <= len(long) <= 900:
        return [], "uzun_boy"
    short = tidy(short.rstrip("."), "")[0]
    extra = [c for c in (mid, short) if 6 <= len(c) <= 300 and not BANNED.search(c)]
    return [long, *extra], ""


def build(
    rows: list[Record], root: Path, out: Path, ask: Callable[[Path, str, float], str], workers: int = 48, name: Callable[[Record], str] = topic
) -> Counter:
    done = {json.loads(x)["id"] for x in out.read_text(encoding="utf-8").splitlines()} if out.exists() else set()
    stats: Counter = Counter(var=len(done))
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def one(r: Record) -> dict:
        tr, why = [], "json"
        for temperature in (0.3, 0.5):
            tr, why = parse(ask(root / r.image, name(r), temperature))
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


def load(path: str | Path) -> dict[str, list[str]]:
    if not Path(path).exists():
        return {}
    rows = map(json.loads, Path(path).read_text(encoding="utf-8").splitlines())
    return {r["id"]: r["tr"] for r in rows if r["tr"]}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Magibu Melez ile Türkçe görsel açıklaması")
    p.add_argument("--manifest", default="data/manifest.jsonl")
    p.add_argument("--root", type=Path, default=Path("data"))
    p.add_argument("--source", default="commons")
    p.add_argument("--out", type=Path, default=Path("data/captions.jsonl"))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    a = p.parse_args(argv)
    rows = [r for r in read(a.manifest) if r.source == a.source]
    # Deneme her konudan örnek görsün: kayıtlar kategori sırasında
    rows = rows[:: max(1, len(rows) // a.limit)][: a.limit] if a.limit else rows
    print(dict(build(rows, a.root, a.out, melez(a.url), a.workers)), flush=True)


if __name__ == "__main__":
    main()
