"""Ad dersi: bilinen kişilerin adı ve işi (Wikidata, CC0) ile uydurulmuş sıradan adlar, eldeki çeviri çiftlerindeki "bir adam / bir kadın" yerine konur.

Yalnız metin: hiçbir kişinin görseli yoktur. Amaç kural: ad çevrilmez, olduğu gibi kalır. Derste hiç geçmeyen kişi ve soyadlarıyla sınanır.

    python scripts/ad_ciftleri.py wd_tr.json data/ceviri.jsonl data/adlar.jsonl data/adlar_sinav.json
"""

import json
import random
import re
import sys
from pathlib import Path

SAKLI = {"Demir", "Çelik", "Yıldız", "Güneş", "Bulut", "Toprak", "Irmak", "Polat", "Ateş", "Koç"}  # anlamı olan soyadları: derste hiç geçmez
UNVAN = {"m": ["Bey", "Amca", "Usta", "Dede"], "f": ["Hanım", "Teyze", "Abla", "Nine"]}
KESIN = {"Barış Manço", "Cem Karaca", "Zeki Müren"}
# Siyasetçi, asker ve din adamları derse girmez
HASSAS = re.compile(r"politic|president|minister|state?sper|sultan|military|soldier|general|killer|criminal|murder|terror|activist|"
                    r"religio|cleric|leader|victim|princ|assassin|killed|cinayet|kurban|siyaset|asker", re.I)
TR = {"m": re.compile(r"\b[Bb]ir adam\b(?!['’])"), "f": re.compile(r"\b[Bb]ir kadın\b(?!['’])")}
EN = {"m": re.compile(r"\b[Aa] man\b"), "f": re.compile(r"\b[Aa] woman\b")}
TEK = ["{}", "{}", "{} portresi", "{} fotoğrafı", "{} gülümsüyor"]
TEK_EN = ["{}", "{}", "A portrait of {}", "A photo of {}", "{}, smiling"]


def kisiler(yol: str) -> list[dict]:
    out = {}
    for r in json.load(open(yol, encoding="utf-8")):
        ad, en = r["ad"]["value"], re.sub(r"\s*\([^)]*\)", "", r["en"]["value"]).split(",")[0].strip()
        c = {"Q6581097": "m", "Q6581072": "f"}.get(r.get("g", {}).get("value", "").split("/")[-1])
        if c and 2 <= len(ad.split()) <= 4 and "(" not in ad and "Turk" in en and len(en) < 70 and not HASSAS.search(en + " " + r.get("tr", {}).get("value", "")):
            en = re.sub(r"\bactor\b", "actress", en) if c == "f" else en
            out[r["p"]["value"]] = {"ad": ad, "is": ("an " if en[0] in "aeiouAEIOU" else "a ") + en, "c": c, "n": int(r["n"]["value"]),
                                  "tr": re.sub(r"\s*\([^)]*\)", "", r.get("tr", {}).get("value", "")).split(",")[0].strip()}
    return list(out.values())


def main(wd: str, ceviri: str, cikti: str, sinav: str) -> None:
    rng = random.Random(7)
    hepsi = kisiler(wd)
    rng.shuffle(hepsi)
    kesin = [k for k in hepsi if k["ad"] in KESIN]
    sakli = [k for k in hepsi if set(k["ad"].split()) & SAKLI]
    kalan = [k for k in hepsi if k not in sakli and k not in kesin]
    sinavda, ders = kalan[:300] + sakli, kalan[300:] + kesin
    onad = {c: sorted({k["ad"].split()[0] for k in ders if k["c"] == c}) for c in "mf"}
    soyad = sorted({k["ad"].split()[-1] for k in ders})
    agirlik = [400 if k["ad"] in KESIN else min(k["n"], 40) for k in ders]  # çok bilinen daha sık
    sahne = {"m": [], "f": []}
    for r in map(json.loads, open(ceviri, encoding="utf-8")):
        for c in "mf":
            if '"' not in r["tr"] and len(TR[c].findall(r["tr"])) == 1 and len(EN[c].findall(r["en"])) == 1 and len(r["tr"].split()) <= 30:
                sahne[c].append((r["tr"], r["en"]))
    print("kişi", len(ders), "sınavda", len(sinavda), "sahne", {c: len(x) for c, x in sahne.items()})

    def koy(c: str, ad: str, en: str) -> dict:
        t, e = rng.choice(sahne[c])
        e = EN[c].sub(lambda _: f"{en},", e, count=1).replace(",,", ",").replace(",.", ".")
        return {"tr": TR[c].sub(lambda _: ad, t, count=1), "en": e.rstrip(",")}

    rows = []
    for k in rng.choices(ders, weights=agirlik, k=24000):
        # İşi yalnız istekte yazıyorsa söylenir (ad.py Vikipedi'den ekler); yoksa uydurmayı öğreniyordu (dil4)
        acik = k["tr"] if 0 < len(k["tr"]) <= 60 and rng.random() < 0.5 else ""
        ad, en = f"{k['ad']} ({acik})" if acik else k["ad"], f"{k['ad']}, {k['is'] if acik or k['ad'] in KESIN else 'a man' if k['c'] == 'm' else 'a woman'}"
        if rng.random() < 0.35:
            i = rng.randrange(len(TEK))
            rows.append({"tr": TEK[i].format(ad), "en": TEK_EN[i].format(en)})
        else:
            rows.append(koy(k["c"], ad, en))
    for _ in range(16000):  # sıradan insanlar: adı korunur, iş uydurulmaz
        c = rng.choice("mf")
        ad = f"{rng.choice(onad[c])} {rng.choice(UNVAN[c]) if rng.random() < 0.4 else rng.choice(soyad)}"
        rows.append(koy(c, ad, f"{ad}, a {'man' if c == 'm' else 'woman'}"))
    rng.shuffle(rows)
    Path(cikti).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    s = [{"istem": (k["ad"] + e).replace("I", "ı").replace("İ", "i").lower(), "ad": k["ad"], "is": k["is"], "tur": "görülmedi"}
         for k, e in zip(sorted(sinavda, key=lambda k: -k["n"])[:60], [" kitap okuyor", " sahnede", "", " parkta yürüyor"] * 15, strict=True)]
    s += [{"istem": f"{a} çay içiyor", "ad": a, "tur": "soyadı"} for x in sorted(SAKLI) for a in (f"{x} Bey", f"Ali {x}")]
    Path(sinav).write_text(json.dumps(s, ensure_ascii=False, indent=0), encoding="utf-8")
    for r in rows[:14]:
        print(r["tr"][:150], "=>", r["en"][:170])


if __name__ == "__main__":
    main(*sys.argv[1:])
