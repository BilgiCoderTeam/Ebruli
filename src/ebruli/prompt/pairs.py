"""İstem modelinin eğitim verisi: uzun görsel açıklaması → {kısa istem, ayrıntılı tarif}.

Yazan model, OpenAI uyumlu yerel bir uçtur (Kıvılcım-9B, llama-server). Açıklamalar olduğu gibi kullanılamaz: 4.000'in 1.842'sinde
"muhtemelen" geçiyor. Örneksiz istemde "kısa" uzun bir cümle oluyordu; örnek verince 3-4 kelimeye indi.

halley'de Mihenk'in canlı model sunucusu (18191) KULLANILMAZ: kullanıcıların yanıtı 0,2 sn'den 20 sn'ye çıktı. En düşük öncelikli ayrı
bir kopya açılır (18290); komutu docs/sunucu.md'de.

    python -m ebruli.prompt.pairs --captions data/itu_long.jsonl --out data/istem_ciftleri.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.request
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..data.manifest import read, split_of
from ..data.turkce import capital

SYSTEM = (
    "Görsel açıklamasını, görsel üreten bir modele yazılacak isteme çevir. Yalnız JSON yaz: "
    '{"kisa":"...","uzun":"..."}\n'
    "kisa: kullanıcının yazacağı 2-6 kelimelik istem, cümle değil. "
    "uzun: yalnız gözle görülenler, 1-3 cümle: nesneler, renkler, malzeme, konum, ışık, çekim açısı. "
    "His, anlam, yorum, tarih bilgisi ve tahmin yazma; yeni nesne ekleme; 'veya' deme, birini seç. Görselde yazı varsa ondan söz etme."
)
SHOTS = [
    (
        "Görüntü, muhtemelen bir kafede, ahşap masanın üzerinde duran beyaz bir fincan kahveyi gösteriyor. Fincanın yanında bir kitap "
        "veya defter var gibi görünüyor. Arka planda bulanık bir pencere ve yumuşak gün ışığı görülüyor.",
        "kafede kahve ve kitap",
        "Ahşap bir masanın üzerinde beyaz fincanda kahve, yanında bir kitap. Arka planda bulanık bir pencere, yumuşak gün ışığı.",
    ),
    (
        "Görüntüde, karlı bir dağ yolunda ilerleyen kırmızı bir otobüs görülmektedir. Yolun iki yanında çam ağaçları sıralanmış durumda "
        "ve gökyüzü gri, bu da havanın soğuk olabileceğini düşündürüyor.",
        "karlı yolda kırmızı otobüs",
        "İki yanı çam ağaçlarıyla kaplı karlı bir dağ yolunda ilerleyen kırmızı bir otobüs, gri gökyüzü, soğuk kış havası.",
    ),
]
# "gösterişli" serbest; betimleyen değil anlatan kalıplar yasak
BANNED = re.compile(
    r"\bgörüntü(de|nün|yü|sü)?\b|\bgörsel(de|in)?\b|\bfotoğraf(ta|ın)\b|\bgöster(iyor|mekte|ilmekte|iliyor)|muhtemel|gibi görün|"
    r"\btasvir|düşündür|olabileceğ|izlenimi|sergile(mekte|niyor|yor)|atmosfer(i|ini) (artır|yarat|güçlendir)|duygusu|"
    r"hissi (ver|yarat|uyandır)|kanıtı olarak|kültürel önem|\b(veya|ya da)\b",
    re.I,
)
# Kesme işareti ("Milano'daki") tırnak sayılmaz: açılış kelimeye bitişik olamaz
QUOTED = re.compile(r"[\"“”]([^\"“”]{1,80})[\"“”]|(?<!\w)['‘]([^'‘’]{2,80})['’](?!\w)")


def quotes(s: str) -> list[str]:
    """Metinde tırnak içinde geçen yazılar. İstem modeli bunları ne değiştirmeli, ne düşürmeli, ne de kendisi eklemeli."""
    return sorted(a or b for a, b in QUOTED.findall(s))


def tidy(short: str, long: str) -> tuple[str, str]:
    """Bozuk cümle yüzünden kaydı atma, yalnız cümleyi at. Fazla uzun kısa istemi virgülden kes."""
    parts = short.split(", ")
    while len(parts) > 1 and len(" ".join(parts).split()) > 6:
        parts.pop()
    short = ", ".join(parts)
    want = set(quotes(short))
    keep = [s for s in re.split(r"(?<=[.!?])\s+", long) if not BANNED.search(s) and set(quotes(s)) <= want]
    return short, " ".join(keep)


# Çizilemeyen dolgu ("huzurlu ve davetkar bir atmosfer"): çiftlerin %39'unda vardı, model her tarife ekliyordu
MOOD = re.compile(
    r"atmosfer|davetkar|huzur|kartpostal|büyüleyici|samimi|kültürel miras|düşünceli|ilham ver|eşsiz|etkileyici|güzelli[kğ]|\bhavası\b|ışık homojen", re.I
)


def drop_mood(long: str) -> str:
    """Virgülle ayrılmış his bildiren parçaları atar; içinde somut şey de geçen uzun parçalara dokunmaz."""
    out = []
    for s in re.split(r"(?<=[.!?])\s+", long):
        parts = re.split(r"[,;] (?![^()]*\))", s.rstrip(".;"))
        if keep := [p for p in parts if not (MOOD.search(p) and len(p.split()) <= 9)]:
            out.append(capital(", ".join(keep)) + ".")
    return " ".join(out)


def from_captions(captions: Path, topics: dict[str, str], per_topic: int = 25) -> list[dict]:
    """Kültür görsellerinin açıklamalarından çift: {"id", "tr": [uzun, kısa]}. `topics`: kimlik → konu ("cezve").

    Konunun kendisi de kısa istem olur ("cezve" → tarif): kullanıcı çoğu zaman tek kelime yazar.
    """
    out, used = [], Counter()
    for r in map(json.loads, captions.read_text(encoding="utf-8").splitlines()):
        if len(r["tr"]) < 2:
            continue
        long, topic = drop_mood(r["tr"][0]), topics.get(r["id"], "")
        named = bool(topic) and _stems(topic) <= _stems(long)  # konu görselde yoksa öğretme
        for k, short in (("k", r["tr"][-1]), ("t", topic if named and used[topic] < per_topic else "")):
            if short and not check(short, long):
                used[topic] += k == "t"
                out.append({"id": f"melez-{k}:{r['id']}", "kaynak": "melez", "split": split_of(r["id"]), "kisa": short, "uzun": long})
    return out


def second_round(first: Path, captions: Path, manifest: Path, out: Path) -> Counter:
    """1. turun çiftleri (dolgudan temizlenmiş) + kültür çiftleri."""
    topics = {r.id: re.sub(r" fotoğrafı$", "", r.tr[0]) for r in read(manifest) if r.source in ("commons", "commons_ara", "ebru")}
    rows = []
    for r in map(json.loads, first.read_text(encoding="utf-8").splitlines()):
        if not r.get("red") and not check(r["kisa"], long := drop_mood(r["uzun"])):
            rows.append({**r, "uzun": long})
    rows += from_captions(captions, topics)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return Counter(f"{r['kaynak']}/{r['split']}" for r in rows)


def _stems(s: str) -> set[str]:
    return {w[:4] for w in re.findall(r"\w{4,}", s.replace("İ", "i").lower())}


def grounded(long: str, source: str) -> float:
    """Tarifteki sözcüklerin ne kadarı kaynakta da geçiyor (ilk 4 harf). Örnekten kopya ve uydurma burada düşük çıkar."""
    a = _stems(long)
    return len(a & _stems(source)) / max(1, len(a))


def check(short: str, long: str, source: str = "") -> str:
    """Boş dize: kullanılabilir. Değilse atılma nedeni."""
    n = len(short.split())
    if not 1 <= n <= 7 or len(short) > 70:
        return "kısa_uzun"
    if short.endswith((".", "!")) or BANNED.search(short):
        return "kısa_cümle"
    if not 40 <= len(long) <= 700:
        return "uzun_boy"
    if BANNED.search(long):
        return "kalıp"
    if quotes(short) != quotes(long):
        return "yazı"
    if source and grounded(long, source) < 0.5:
        return "uydurma"
    if long.strip() == source.strip():
        return "aynı"
    return ""


def parse(text: str) -> tuple[str, str] | None:
    try:
        j = json.loads(text[text.index("{") : text.rindex("}") + 1])
        return " ".join(str(j["kisa"]).split()).rstrip("."), " ".join(str(j["uzun"]).split())
    except (ValueError, KeyError, TypeError):
        return None


def local_model(url: str, timeout: float = 180) -> Callable[[str, float], str]:
    head = [{"role": "system", "content": SYSTEM}]
    for src, short, long in SHOTS:
        head += [
            {"role": "user", "content": src},
            {"role": "assistant", "content": json.dumps({"kisa": short, "uzun": long}, ensure_ascii=False)},
        ]

    def ask(caption: str, temperature: float) -> str:
        body = {
            "messages": [*head, {"role": "user", "content": caption}],
            "temperature": temperature,
            "max_tokens": 260,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        req = urllib.request.Request(
            f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)["choices"][0]["message"]["content"]

    return ask


def yield_to_users(gateway: str) -> Callable[[], float]:
    """Aynı modeli Mihenk kullanıcıları da kullanır: sırada biri varken istek atma."""

    def wait() -> float:
        t0 = time.time()
        while gateway:
            try:
                with urllib.request.urlopen(f"{gateway}/models", timeout=5) as r:
                    if not json.load(r).get("queued"):
                        break
            except (OSError, ValueError):
                pass  # ağ geçidi yanıt vermiyorsa da bekle: yoğun ya da yeniden başlıyor olabilir
            time.sleep(2)
        return time.time() - t0

    return wait


def build(
    rows: list[dict], out: Path, ask: Callable[[str, float], str], wait: Callable[[], float] = lambda: 0.0, workers: int = 1
) -> Counter:
    """`rows`: {"id", "text"}. Atılanlar da nedeniyle yazılır: yeniden çalıştırınca tekrar sorulmaz."""
    done = set()
    if out.exists():
        done = {json.loads(x)["id"] for x in out.read_text(encoding="utf-8").splitlines() if x.strip()}
    stats: Counter = Counter(var=len(done))
    out.parent.mkdir(parents=True, exist_ok=True)

    def one(r: dict) -> dict:
        short, long, why, waited = "", "", "json", 0.0
        for temperature in (0.2, 0.6):  # bozuksa bir kez daha, biraz daha serbest
            waited += wait()
            p = parse(ask(r["text"], temperature))
            if p:
                short, long = tidy(*p)
                why = check(short, long, r["text"])
            if not why:
                break
        row = {"id": r["id"], "kaynak": r["id"].split(":")[0], "split": split_of(r["id"]), "kisa": short, "uzun": long}
        return {**row, "red": why, "bekleme": waited}

    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as pool:
        for row in pool.map(one, [r for r in rows if r["id"] not in done]):
            stats["bekleme_sn"] += round(row.pop("bekleme"))
            stats[f"atıldı_{row['red']}" if row["red"] else "eklendi"] += 1
            if not row["red"]:
                del row["red"]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
    return stats


# --- Tırnaklı yazı: ayrıntılı tarifte yazı harfi harfine kalmalı ---
SURFACES = [
    ("tabela", ["ahşap bir dükkân tabelası", "ferforje çerçeveli bir tabela", "eski, boyası dökülmüş metal bir tabela"], ["kabartma", "oyma", "elle boyanmış"]),
    ("afiş", ["tuğla duvara asılmış bir afiş", "sade tasarımlı bir afiş", "retro bir sinema afişi"], ["iri, kalın", "ince uzun", "serifli"]),
    ("kitap kapağı", ["bez ciltli bir kitap kapağı", "minimal bir kitap kapağı", "ahşap masada duran bir kitap"], ["yaldızlı", "beyaz", "daktilo tipi"]),
    ("neon", ["karanlık bir duvarda parlayan neon ışık", "yağmurlu bir sokakta neon tabela"], ["kırmızı ışıklı", "turkuaz ışıklı"]),
    ("tişört", ["askıda duran beyaz bir tişört", "siyah pamuklu bir tişört"], ["ortalanmış, kalın", "el yazısı tarzında"]),
    ("pasta", ["üzeri kremayla kaplı bir doğum günü pastası", "çikolatalı bir pasta"], ["kremayla yazılmış", "çikolatayla yazılmış"]),
    ("kara tahta", ["okul sınıfında bir kara tahta", "kafe önünde duran küçük bir kara tahta"], ["tebeşirle yazılmış", "özenli, tebeşir"]),
    ("davetiye", ["kenarları ebru desenli bir davetiye", "krem rengi kâğıda basılmış bir davetiye"], ["zarif, el yazısı", "ince, yaldızlı"]),
    ("kupa", ["masada duran seramik bir kupa", "buharı tüten beyaz bir kupa"], ["lacivert", "elle boyanmış"]),
    ("pankart", ["iki direk arasına gerilmiş bir pankart", "kalabalığın taşıdığı kumaş bir pankart"], ["iri, kırmızı", "siyah, kalın"]),
]
LIGHTS = ["yumuşak gün ışığı", "akşam güneşi", "loş, sıcak iç mekân ışığı", "bulutlu gün ışığı", "yandan gelen stüdyo ışığı"]
VIEWS = ["yakın çekim", "karşıdan görünüm", "arka plan bulanık", "sade arka plan", "hafif yukarıdan bakış"]
SHORTS = ['"{t}" yazan {s}', '{s}, üstünde "{t}" yazsın', 'üzerinde "{t}" yazılı {s}', '{s} "{t}"']


def quoted(n: int, seed: int = 0) -> list[dict]:
    from ..data.text_render import PHRASES, WORDS

    rng, out, seen = random.Random(seed), [], set()
    while len(out) < n:
        t = rng.choice(PHRASES) if rng.random() < 0.6 else " ".join(rng.sample(WORDS, rng.randint(1, 2)))
        name, scenes, letters = rng.choice(SURFACES)
        short = rng.choice(SHORTS).format(t=t, s=name)
        scene = rng.choice(scenes)
        long = (
            f'{scene[0].replace("i", "İ").upper() + scene[1:]}, üzerinde {rng.choice(letters)} harflerle "{t}" yazısı. '
            f"{rng.choice(LIGHTS).capitalize()}, {rng.choice(VIEWS)}."
        )
        if (short, long) in seen:
            continue
        seen.add((short, long))
        # Aynı yazı iki tarafa düşmesin
        out.append({"id": f"yazi:{seed}-{len(out)}", "kaynak": "yazi", "split": split_of(f"text:{t.lower()}"), "kisa": short, "uzun": long})
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="kısa istem → ayrıntılı tarif çiftleri")
    p.add_argument("--captions", type=Path, required=True, help='satır başına {"id", "text"}')
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--reverse", action="store_true", help="sondan başla: halley baştan giderken")
    p.add_argument("--part", default="0/1", help="i/n: listeyi n makineye böl, bu i. parça (0'dan başlar)")
    p.add_argument("--workers", type=int, default=1, help="aynı anda istek (sunucunun paralel yuva sayısı)")
    p.add_argument("--quoted", type=int, default=0, help="tırnaklı yazı çifti sayısı")
    p.add_argument("--url", default="http://127.0.0.1:18290")
    p.add_argument("--gateway", default="http://127.0.0.1:8093", help="boş verilirse kullanıcı sırasına bakılmaz")
    a = p.parse_args(argv)
    rows = [json.loads(x) for x in a.captions.read_text(encoding="utf-8").splitlines() if x.strip()]
    if a.reverse:
        rows.reverse()
    i, n = map(int, a.part.split("/"))
    rows = rows[i::n]
    if a.quoted:
        have = {json.loads(x)["id"] for x in a.out.read_text(encoding="utf-8").splitlines()} if a.out.exists() else set()
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "a", encoding="utf-8") as f:
            for r in quoted(a.quoted):
                if r["id"] not in have:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(dict(build(rows[: a.limit or None], a.out, local_model(a.url), yield_to_users(a.gateway), a.workers)), flush=True)


if __name__ == "__main__":
    main()
