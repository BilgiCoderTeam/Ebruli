"""Türkiye dersi: yerler, yapılar, yemekler, çalgılar ve hayvan ırkları (Wikidata, CC0). Adı ve ne olduğu; yanlış yazılmış hâlleriyle. Yalnız metin.

    python scripts/kultur_ciftleri.py kultur_wd.json data/kultur_ek.jsonl data/kultur_sinav.json
"""

import json
import random
import re
import sys
from pathlib import Path

from dil_egit import yanlis

NE = re.compile(r"\b(city|district|town|village|island|lake|mountain|volcano|river|castle|fortress|mosque|palace|museum|tower|bridge|church|monastery|ruins?|"
                r"archaeological|ancient|region|square|market|bazaar|valley|waterfall|beach|bay|strait|peninsula|springs|cave|park|mausoleum|tomb|caravanserai|"
                r"aqueduct|theatre|temple|site|neighbou?rhood|capital|food|dish|dessert|drink|soup|bread|cheese|pastry|sweet|salad|sausage|meatballs?|yogh?urt|"
                r"coffee|tea|confection|breed|instrument|lute|drum|flute|oboe|horn|dumplings?|kebab)\b", re.I)
YOK = re.compile(r"\b(club|team|party|battle|war|massacre|genocide|attack|earthquake|airline|company|university|airport|stadium|league|province|election|crash|"
                 r"organi[sz]ation|channel|newspaper|bank|prison|treaty)\b", re.I)
YERLI = [("{l} gün batımı", "Sunset in {E}"), ("{l} kar yağarken", "Snow falling in {E}"), ("{l} bir sabah", "A morning in {E}"), ("{l} gece", "{E} at night"),
         ("{w} manzarası", "A view of {E}")]
SEY = [("masada {w}", "{E} on a table"), ("{w} yakın çekim", "A close up of {E}"), ("tabakta {w}", "{E} on a plate")]


def ek(w: str, tur: str) -> str:
    """Belirtme (-ı) ve bulunma (-da) eki: ünlü ve ünsüz uyumuyla."""
    u = [c for c in w.lower().replace("i̇", "i") if c in "aeıioöuü"] or ["e"]
    if tur == "da":
        return ("t" if w[-1].lower() in "fstkçşhp" else "d") + ("a" if u[-1] in "aıou" else "e")
    return ("y" if w[-1].lower() in "aeıioöuü" else "") + {"a": "ı", "ı": "ı", "e": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}[u[-1]]


def main(wd: str, cikti: str, sinav: str) -> None:
    rng = random.Random(5)
    soz = {}
    for r in json.load(open(wd, encoding="utf-8")):
        d = r["d"].split(";")[0].strip().rstrip(".")
        if NE.search(d) and not YOK.search(d + " " + r["en"]) and 10 < len(d) <= 90 and re.fullmatch(r"[\wçğıöşüâîûÇĞİÖŞÜ' -]{3,40}", r["tr"]):
            if r["tr"] not in soz or r["n"] > soz[r["tr"]]["n"]:
                soz[r["tr"]] = {**r, "d": d}
    hepsi = sorted(soz.values(), key=lambda r: r["tr"])
    rng.shuffle(hepsi)
    sinavda, ders = hepsi[:80], hepsi[80:]
    print("konu", len(ders), "sınavda", len(sinavda), {t: sum(r["t"] == t for r in ders) for t in ("yer", "yemek", "hayvan")})
    rows = []
    for r in rng.choices(ders, weights=[min(r["n"], 80) ** 0.5 for r in ders], k=30000):
        w, d = r["tr"], r["d"]
        a = "" if re.match(r"(an?|the|one|former|type)\b", d, re.I) else "an " if d[0].lower() in "aeiou" else "a "
        en = f"{r['en']}, {a}{d}"
        y = yanlis(w, rng) if rng.random() < 0.35 else w
        k = "" if rng.random() < 0.5 else "'"
        u = rng.random()
        if u < 0.4:
            rows.append((y, en))
        elif u < 0.65:
            rows.append((f"{y}{k}{ek(y, 'i')} {rng.choice(['çiz', 'çizer misin', 'göster'])}", en))
        else:
            t, e = rng.choice(YERLI if r["t"] == "yer" else SEY)
            rows.append((t.format(w=y, l=f"{y}{k}{ek(y, 'da')}"), (lambda s: s[0].upper() + s[1:])(e.format(E=en))))
    Path(cikti).write_text("".join(json.dumps({"tr": t, "en": e}, ensure_ascii=False) + "\n" for t, e in rows), encoding="utf-8")
    s = [{"istem": r["tr"].lower().replace("i̇", "i") if i % 2 else f"{yanlis(r['tr'], rng)} çiz", "ad": r["en"], "ne": r["d"], "tur": "Türkiye"} for i, r in enumerate(sinavda)]
    Path(sinav).write_text(json.dumps(s, ensure_ascii=False, indent=0), encoding="utf-8")
    for t, e in rows[:16]:
        print(t, "=>", e[:140])


if __name__ == "__main__":
    main(*sys.argv[1:])
