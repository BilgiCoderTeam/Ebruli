"""Sözcük dersi: Vikisözlük'ün Türkçe adları (kaikki.org, CC BY-SA) eldeki çeviri çiftlerine yerleştirilir. Yalnız metin.

"masanın üzerinde duran bir vazo" + mızıka = harmonica → "masanın üzerinde duran bir mızıka". 
Yalnız görsel açıklamalarında geçen (çizilebilir) karşılıklar alınır.

    python scripts/sozcuk_ciftleri.py sozluk.json data/ceviri.jsonl data/ceviri3.jsonl data/sozcuk.jsonl data/sozcuk_sinav.json
"""

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

TASIYAN = [("vazo", "vase"), ("kitap", "book"), ("kutu", "box"), ("şişe", "bottle"), ("çanta", "bag"), ("şapka", "hat"), ("saat", "clock"),
           ("bardak", "glass"), ("kupa", "mug"), ("sepet", "basket"), ("oyuncak", "toy"), ("çiçek", "flower"), ("heykel", "statue"), ("lamba", "lamp")]
# İnsanı anlatan sözcükler "bir adam" yerine konur: ad dersi "mahalle bakkalı"nı kişi adı sanmaya başlamıştı (dil5)
INSAN = {"grandfather", "grandmother", "shepherd", "baker", "grocer", "butcher", "tailor", "barber", "fisherman", "farmer", "teacher", "doctor", "nurse",
         "soldier", "sailor", "musician", "singer", "dancer", "painter", "sculptor", "cook", "waiter", "porter", "blacksmith", "carpenter", "miner", "child",
         "boy", "girl", "bride", "groom", "guest", "neighbour", "neighbor", "worker", "driver", "student", "scientist", "engineer", "player", "wrestler",
         "archer", "hunter", "gardener", "postman", "photographer", "knight", "king", "queen", "beggar", "dervish", "jeweler", "weaver", "shoemaker",
         "uncle", "aunt", "father", "mother", "old man", "old woman", "athlete", "firefighter", "pilot", "clown", "magician", "peasant", "villager"}
BILDIRILEN = {"mızıka", "kalemlik", "fındık", "zurna", "simitçi", "kangal"}
KALIP = [("{}", "{A}"), ("{}", "{A}"), ("bir {}", "{A}"), ("{} fotoğrafı", "A photo of {a}"), ("beyaz zeminde {}", "{A} on a white background"),
         ("masanın üstünde bir {}", "{A} on a table"), ("tahta masada duran {}", "{A} on a wooden table"), ("{} yakın çekim", "A close up of {a}")]


def sade(g: str) -> str:
    """ "hazelnut, filbert, the nutlike fruit…" → "hazelnut" """
    g = re.sub(r"\([^)]*\)", "", g).split(",")[0].split(";")[0].strip().rstrip(".")
    return re.sub(r"^(an?|the) ", "", g, flags=re.I)


def tekli(g: str) -> str:
    return f"{'an' if g[0].lower() in 'aeiou' else 'a'} {g}"


def main(sozluk: str, genis: str, sahne: str, cikti: str, sinav: str, disla: str = "") -> None:
    """`disla`: önceki sınav; oradaki sözcükler ve karşılıkları derse girmez (dil6'da küme yeniden karılınca sınav derse sızmıştı)."""
    rng = random.Random(11)
    n: Counter = Counter()
    for r in map(json.loads, open(genis, encoding="utf-8")):
        k = re.findall(r"[a-z]+", r["en"].lower())
        for i, w in enumerate(k[:-1]):
            if w in ("a", "an"):
                n.update({" ".join(k[i + 1:i + 1 + u]) for u in (1, 2, 3)})
    soz = []
    for s in json.load(open(sozluk, encoding="utf-8")):
        if s["w"] in BILDIRILEN:
            soz.append({"w": s["w"], "en": sade(s["g"][0]), "a": s["a"], "n": 60})
            continue
        g = next((x for x in map(sade, s["g"]) if re.fullmatch(r"[a-z]+( [a-z]+){0,2}", x) and n[x] >= (3 if " " in x else 12)), None)
        if g and g == sade(s["g"][0]):  # yalnız ilk anlam: sık olan
            soz.append({"w": s["w"], "en": g, "a": s["a"], "n": n[g]})
    if disla:
        eski = {r["ad"] for r in json.load(open(disla, encoding="utf-8"))}
        soz = [s for s in soz if s["en"] not in eski]
    rng.shuffle(soz)
    bildirilen = [s for s in soz if s["w"] in BILDIRILEN]  # kullanıcıların yanlış çıktığını bildirdikleri derse girer, sınava değil
    kalan = [s for s in soz if s["w"] not in BILDIRILEN]
    sinavda, ders = kalan[:150], kalan[150:] + bildirilen * 8
    yuva = []
    for r in map(json.loads, open(sahne, encoding="utf-8")):
        if '"' in r["tr"] or len(r["tr"].split()) > 22:
            continue
        for t, e in TASIYAN:
            if len(re.findall(rf"\bbir {t}\b(?!['’])", r["tr"])) == 1 and len(re.findall(rf"\b{e}\b", r["en"])) == 1 and re.search(rf"\ban? {e}\b", r["en"]):
                yuva.append((r["tr"], r["en"], t, e))
                break
    insan = [s for s in ders if s["en"] in INSAN]
    kisi_yuva = [(r["tr"], r["en"]) for r in map(json.loads, open(sahne, encoding="utf-8"))
                 if '"' not in r["tr"] and len(re.findall(r"\b[Bb]ir adam\b(?!['’])", r["tr"])) == 1 and len(re.findall(r"\b[Aa] man\b", r["en"])) == 1]
    print("insan", len(insan), "yuva", len(kisi_yuva), [s["w"] for s in insan][:12])
    print("sözcük", len(ders), "sınavda", len(sinavda), "yuva", len(yuva), Counter(y[2] for y in yuva).most_common(6))
    rows = []
    for s in rng.choices(ders, weights=[min(s["n"], 60) ** 0.35 for s in ders], k=60000):
        u, a = rng.random(), tekli(s["en"])
        if insan and rng.random() < 0.3:
            s, (t, e) = rng.choice(insan), rng.choice(kisi_yuva)
            a = tekli(s["en"])
            if rng.random() < 0.5:
                tr = re.sub(r"\b[Bb]ir adam\b", rng.choice(["", "bir "]) + s["w"], t, count=1)
                en = re.sub(r"\b[Aa] man\b", lambda m, a=a: a if m[0][0] == "a" else a[0].upper() + a[1:], e, count=1)
            else:
                tr, en = s["w"], a[0].upper() + a[1:]
        elif u < 0.4 and yuva:
            t, e, x, y = rng.choice(yuva)
            tr = re.sub(rf"\bbir {x}\b", f"bir {s['w']}", t, count=1)
            en = re.sub(rf"\b([Aa])n? {y}\b", lambda m, a=a: a if m[1] == "a" else a[0].upper() + a[1:], e, count=1)
        elif u < 0.6 and s["a"]:  # "mızıkayı çiz": istenen şey çizimin kendisi değil, mızıka
            tr, en = f"{s['a']} {rng.choice(['çiz', 'çizer misin', 'yap'])}", a[0].upper() + a[1:]
        elif u < 0.7:
            tr, en = rng.choice([f"bana bir {s['w']} çiz", f"{s['w']} çiz", f"bir {s['w']} görseli yap"]), a[0].upper() + a[1:]
        else:
            t, e = rng.choice(KALIP)
            tr, en = t.format(s["w"]), e.format(A=a[0].upper() + a[1:], a=a)
        rows.append({"tr": tr, "en": en})
    Path(cikti).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    Path(sinav).write_text(json.dumps([{"istem": s["w"] if i % 2 else f"masada duran bir {s['w']}", "ad": s["en"], "tur": "sözcük"}
                                       for i, s in enumerate(sinavda)],
                                      ensure_ascii=False, indent=0), encoding="utf-8")
    for r in rows[:24]:
        print(r["tr"][:110], "=>", r["en"][:130])
    print([s for s in ders if s["w"] in ("mızıka", "kalemlik", "fındık")])


if __name__ == "__main__":
    main(*sys.argv[1:])
