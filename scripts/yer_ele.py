# ruff: noqa
import collections
import json
import shutil
from pathlib import Path

from PIL import Image, ImageStat


def A(s):
    o = set()
    for x in s.split():
        a, _, b = x.partition("-")
        o |= set(range(int(a), int(b or a) + 1))
    return o


SEC = {  # elle seçilenler (30 Aralık 2026)
    "Galata Köprüsü": "3 4 10 13 17-23 28-29 31-33 45-47 52 53 57 62-65 69 70 73-75",
    "Boğaziçi Köprüsü": "9 10 13 16 20 21 31 32 36 38 39 40 42 47 50 58 59 61 62 64 67 68 69 71 76",
    "Ağrı Dağı": "0 4 13 16 18 24 25 27 29 33 34 39 43 45 47 49 50 55 58 62 63 65 66 68",
    "Bodrum Kalesi": "6-10 12 13 15 16 20 21 24 26-31 33 35 36 42 43 49",
    "Yerebatan Sarnıcı": "3 33-38 42-45 48-50 52-57",
    "Ortaköy Camii": "2 5 7 9 11 13 14 16 18-20 22-25 34 37 43 48 51 55 64 68-71 73 78 79",
    "1915 Çanakkale Köprüsü": "0 3 6 8 9 20 21 25 27 28 35 41 42 47 49 51 54-56",
    "davul zurna": "9 10 14 18 19 20 46 48 51 57 59 62 65-69 71-73 76 77",
    "Malabadi Köprüsü": "0 4 8 10 11 13-25 27 28",
    "kanun": "1-4 8 9 11 14 17-19 21 22 25 29 39-41",
    "cezve": "0-3 7-10 12 16 18 21 22 24 27-33 38-42",
    "Anıtkabir": "1 2 6-8 11 12 14 15 17-19 24-27 29 33 38",
    "Çanakkale Şehitler Abidesi": "3 4 6-9 11 12 14 15 20 21 23 25-28 31 33-35 37 38 40 43 45-49 51 55 56 59 60",
    "Salda Gölü": "5 6 8 11 12 15-20 23 26-29",
}
TUM = "İzmir Saat Kulesi|İshak Paşa Sarayı|Varda Köprüsü|Rize çay bahçesi|Karadeniz yaylası|Kaputaş Plajı|İstanbul sokak kedisi|midye dolma|Hasankeyf|Emirgan Korusu|Karadeniz serenderi".split(
    "|"
)
k = Path("/dev/shm/ek3")
h = Path("/dev/shm/ek3s")
shutil.rmtree(h, ignore_errors=True)
h.mkdir()
g = collections.defaultdict(list)
for l in open(k / "manifest.jsonl"):
    r = json.loads(l)
    g[r["tr"][0].replace(" fotoğrafı", "")].append(r)
say = {}
out = []
for ad, l in g.items():
    if ad in SEC:
        l = [l[i] for i in sorted(A(SEC[ad]))]
    elif ad not in TUM:
        continue
    n = 0
    for r in l:
        im = Image.open(k / r["image"]).convert("HSV").resize((64, 64))
        s = ImageStat.Stat(im).mean
        if s[2] < 38 or s[1] < 14:
            continue  # karanlık ya da siyah-beyaz
        d = h / r["image"]
        d.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(k / r["image"], d)
        out.append(r)
        n += 1
    say[ad] = n
(h / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
(h / "puan.jsonl").write_text("".join(json.dumps({"id": r["id"], "begeni": 5.5}) + "\n" for r in out))
print(len(out), say)
