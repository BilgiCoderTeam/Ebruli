"""Üretilen görseldeki Türkçe yazı doğru mu? Harf harf ölçer.

    python -m ebruli.eval_text uret outputs/harf-taban                                      # eğitilmemiş model
    python -m ebruli.eval_text uret outputs/harf-1 --lora outputs/lora-768/best
    python -m ebruli.eval_text oku outputs/harf-taban outputs/harf-1 --url http://127.0.0.1:8000
    python -m ebruli.eval_text tablo outputs/harf-taban outputs/harf-1
    python -m ebruli.eval_text hakem data/dotting --url http://127.0.0.1:8000               # okuyucunun kendi hatası

İki bölüm: Dotting Test (Fırat Gelbal, CC BY 4.0; 15 yazı × 7 istem, 40 modelin sonucu açık) ve eğitimde hiç geçmeyen kendi 30 yazımız.
Dotting'deki birkaç kelime (İstanbul, Kadıköy, ışık, Işıl) eğitim verimizde geçiyor: asıl gösterge kendi listemizdir.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DOTTING = "https://huggingface.co/datasets/fge-auto/dotting-test/resolve/0bcc6877c7d23f4e615b5470f06b1c00e7db7311/"
YAZILAR = [
    "Kırmızı Şapka", "Günübirlik Tur", "Yeğenim Ilgaz", "Sığırcık Köyü", "İğde Ağacı", "Şıngır mıngır", "Üşüyen Kardan Adam", "Öğle Arası",
    "Ağırbaşlı Öğütler", "Çırağan Yokuşu", "Isırgan Otu", "İçli İçli Ağlama", "Yığınla Kitap", "Kılçıksız Balık", "Gıcır Gıcır", "Bölünmüş Yol",
    "Sıfır Atık", "Güçlü Kadınlar", "Işıltılı Günler", "Rıhtım İstasyonu", "Düğümlü İp", "Ağız Tadı", "Çığırtkan", "ÇIĞIRINDAN ÇIKTI", "İLK GÜNÜN IŞIĞI",
    "Büyükşehir Belediyesi", "Hıçkırık", "Şöyle böyle", "Iğdır'dan sevgiler", "Göğe bakalım",
]
KALIP = ['Üzerinde "{}" yazan ahşap bir tabela', 'Beyaz zemin üzerine siyah harflerle "{}" yazısı', 'Tuğla duvarda parlayan "{}" yazılı neon tabela']
OZEL = "ıiğşçöü"
OKU = (
    "Görselde yazan metni harfi harfine yaz. Yazım yanlışını düzeltme, tahmin etme: noktasız ı ile noktalı i'yi, ş ile s'yi, ğ ile g'yi ayırt et. "
    "Yalnız o metni yaz, başka hiçbir şey yazma. Okunabilir yazı yoksa: YOK"
)


def fold(s: str) -> str:
    """Türkçe kurala göre küçük harf, noktalama yok: "KADIKÖY" = "Kadıköy", ama "KADİKÖY" değil."""
    s = s.replace("I", "ı").replace("İ", "i").lower().replace("’", "'")
    return " ".join(re.sub(r"[^\w\s']", " ", s).split())


def align(a: str, b: str) -> list[tuple[str, str]]:
    """En az düzeltmeyle hizalama: (hedef harf, okunan harf); boş dize silinen ya da eklenen."""
    n, m = len(a), len(b)
    d = [[i + j if i * j == 0 else 0 for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    out, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (a[i - 1] != b[j - 1]):
            i, j = i - 1, j - 1
            out.append((a[i], b[j]))
        elif i and d[i][j] == d[i - 1][j] + 1:
            i -= 1
            out.append((a[i], ""))
        else:
            j -= 1
            out.append(("", b[j]))
    return out[::-1]


def score(rows: list[dict]) -> dict:
    """`rows`: {"yazi", "okunan"}. Tam doğru oranı, harf doğruluğu, özel harfler ve en sık karışmalar."""
    exact = total = right = 0
    special, mixed = defaultdict(lambda: [0, 0]), Counter()
    for r in rows:
        t, o = fold(r["yazi"]), fold(r["okunan"])
        exact += t == o
        for x, y in align(t, o):
            if not x or x == " ":
                continue
            total += 1
            right += x == y
            if x in OZEL:
                special[x][0] += x == y
                special[x][1] += 1
            if x != y and y:
                mixed[f"{x}→{y}"] += 1
    return {
        "görsel": len(rows),
        "tam": exact / max(1, len(rows)),
        "harf": right / max(1, total),
        "özel": {k: special[k][0] / special[k][1] for k in OZEL if special[k][1]},
        "karışan": mixed.most_common(6),
    }


def prompts() -> list[dict]:
    rows, seen = [], set()
    with urllib.request.urlopen(DOTTING + "data/generation-benchmark.jsonl", timeout=120) as r:
        for line in r:
            j = json.loads(line)
            if j["prompt_text"] and (k := (j["prompt_text"], j["seed"])) not in seen:  # insan denetimi satırlarında istem boş
                seen.add(k)
                rows.append({"bolum": "dotting", "yazi": j["target_text"], "istem": j["prompt_text"], "tohum": j["seed"]})
    rows += [{"bolum": "kendi", "yazi": t, "istem": k.format(t), "tohum": 1} for t in YAZILAR for k in KALIP]
    return [{"id": f"{i:03d}", **r} for i, r in enumerate(rows)]


def generate(out: Path, lora: str | None, size: int, steps: int, part: str, hint: bool = False) -> None:
    import torch
    from diffusers import ZImagePipeline

    from .config import Config
    from .spell import spell

    c = Config()
    pipe = ZImagePipeline.from_pretrained(c.model.id, revision=c.model.revision, torch_dtype=torch.bfloat16).to("cuda")
    if lora:
        pipe.load_lora_weights(lora)
    pipe.set_progress_bar_config(disable=True)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "istemler.jsonl"
    if not f.exists():
        f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in prompts()), encoding="utf-8")
    i, n = map(int, part.split("/"))
    for r in [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()][i::n]:
        if not (p := out / f"{r['id']}.webp").exists():
            g, ask = torch.Generator("cuda").manual_seed(r["tohum"]), spell(r["istem"]) if hint else r["istem"]
            pipe(prompt=ask, height=size, width=size, num_inference_steps=steps, guidance_scale=4.0, generator=g).images[0].save(p, quality=92)


def reader(url: str, model: str = "magibu-melez") -> Callable[[Path], str]:
    from .data.caption import data_url

    def ask(path: Path) -> str:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": data_url(path, 1024)}}, {"type": "text", "text": OKU}]}],
            "temperature": 0,
            "max_tokens": 200,
            "chat_template_kwargs": {"enable_thinking": False},
            "mm_processor_kwargs": {"max_soft_tokens": 1120},  # noktaları seçebilsin
        }
        req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            t = " ".join(json.load(r)["choices"][0]["message"]["content"].split())
        return "" if t.strip(".") == "YOK" else t

    return ask


def read_all(d: Path, ask: Callable[[Path], str], workers: int = 32) -> list[dict]:
    rows = [r for r in map(json.loads, (d / "istemler.jsonl").read_text(encoding="utf-8").splitlines()) if (d / f"{r['id']}.webp").exists()]
    with ThreadPoolExecutor(workers) as pool:
        for r, t in zip(rows, pool.map(lambda r: ask(d / f"{r['id']}.webp"), rows), strict=True):
            r["okunan"] = t
    (d / "okuma.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return rows


def judge(root: Path, ask: Callable[[Path], str], workers: int = 32) -> dict:
    """İnsan etiketli görsellerde okuyucunun "doğru yazılmış" kararı insanla ne kadar uyuşuyor."""
    rows = [json.loads(x) for x in (root / "human_labeled.jsonl").read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if (root / r["image"]).exists()]
    with ThreadPoolExecutor(workers) as pool:
        got = list(pool.map(lambda r: ask(root / r["image"]), rows))
    c: Counter = Counter()
    for r, t in zip(rows, got, strict=True):
        c[("insan doğru" if r["human_label"] == "correct" else "insan yanlış", "okuyucu doğru" if fold(t) == fold(r["target_text"]) else "okuyucu yanlış")] += 1
    same = c["insan doğru", "okuyucu doğru"] + c["insan yanlış", "okuyucu yanlış"]
    return {"görsel": len(rows), "uyum": same / max(1, len(rows)), **{" / ".join(k): v for k, v in c.items()}}


def table(dirs: list[Path]) -> str:
    head = "| Model | Bölüm | Görsel | Tam doğru | Harf | " + " | ".join(OZEL) + " | En sık karışan |"
    out = [head, "|" + "---|" * (head.count("|") - 1)]
    for d in dirs:
        rows = [json.loads(x) for x in (d / "okuma.jsonl").read_text(encoding="utf-8").splitlines()]
        for b in ("kendi", "dotting"):
            if part := [r for r in rows if r["bolum"] == b]:
                s = score(part)
                sp = " | ".join(f"%{100 * s['özel'][k]:.0f}" if k in s["özel"] else "–" for k in OZEL)
                mix = ", ".join(f"{k} ({v})" for k, v in s["karışan"])
                out.append(f"| {d.name} | {b} | {s['görsel']} | %{100 * s['tam']:.0f} | %{100 * s['harf']:.1f} | {sp} | {mix} |")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="görseldeki Türkçe yazının doğruluğu")
    p.add_argument("is_", metavar="is", choices=["uret", "oku", "tablo", "hakem"])
    p.add_argument("dirs", nargs="+", type=Path)
    p.add_argument("--lora")
    p.add_argument("--size", type=int, default=768)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--part", default="0/1")
    p.add_argument("--ipucu", action="store_true", help="yazının harfleri istemin sonuna tek tek eklenir")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    a = p.parse_args(argv)
    if a.is_ == "uret":
        generate(a.dirs[0], a.lora, a.size, a.steps, a.part, a.ipucu)
    elif a.is_ == "oku":
        for d in a.dirs:
            read_all(d, reader(a.url))
        print(table(a.dirs))
    elif a.is_ == "tablo":
        print(table(a.dirs))
    else:
        print(json.dumps(judge(a.dirs[0], reader(a.url)), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
