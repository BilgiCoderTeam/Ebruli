"""Modelin kendi çizdiği doğru ve yanlış yazılardan tercih verisi (`ebruli.tercih`). Yarıda kalırsa sürer.

    python scripts/ornekle.py istem outputs/tercih --n 400                                   # istem listesi
    python scripts/ornekle.py ciz outputs/tercih --lora outputs/foto-768/last+outputs/son-1024/last --tohum 4
    python scripts/ornekle.py oku outputs/tercih --okuyucu outputs/okuyucu/t4b --okuyucu outputs/okuyucu/t4c
    python scripts/ornekle.py topla outputs/tercih --lora … --okuyucu … --okuyucu …          # çiz ve oku: hem doğrusu hem yanlışı bulunana kadar
"""

import argparse
import json
import random
import time
from pathlib import Path

KALIP = [  # Türkçe, İngilizce
    ('Üzerinde "{}" yazan ahşap bir tabela', 'A wooden sign with "{}" on it'),
    ('Ahşap levhada "{}" yazısı', 'The text "{}" on a wooden board'),
    ('Beyaz zemin üzerine siyah harflerle "{}" yazısı', '"{}" written in black letters on a white background'),
    ('Tuğla duvarda parlayan "{}" yazılı neon tabela', 'A glowing neon sign that says "{}" on a brick wall'),
    ('Vitrin camında "{}" yazan bir dükkân', 'A shop with "{}" written on its window'),
    ('Kapağında "{}" yazan bir kitap', 'A book with "{}" on its cover'),
    ('Üzerinde "{}" yazan beyaz bir tişört', 'A white T-shirt with "{}" printed on it'),
    ('Duvarda asılı, "{}" yazan bir afiş', 'A poster on a wall that says "{}"'),
    ('Üzerinde "{}" yazan seramik bir kupa', 'A ceramic mug with "{}" on it'),
    ('Kara tahtada tebeşirle yazılmış "{}"', '"{}" written in chalk on a blackboard'),
    ('Üzerinde "{}" yazan mavi bir sokak tabelası', 'A blue street sign that says "{}"'),
    ('Üzerinde "{}" yazan bir pasta', 'A cake with "{}" written on it'),
    ('Taşa oyulmuş "{}" yazısı', '"{}" carved into stone'),
    ('Kaldırımda, üzerinde "{}" yazan ayaklı bir tabela', 'A sidewalk sign that says "{}"'),
    ('Dükkânın üstünde ışıklı "{}" tabelası', 'An illuminated shop sign that says "{}"'),
    ('Etiketinde "{}" yazan bir kavanoz', 'A jar with a label that says "{}"'),
]


def istem(out: Path, n: int, seed: int) -> None:
    from ebruli.data.turkce import SINAV, TURLER, lower, phrase
    from ebruli.spell import spell

    rng, rows, seen = random.Random(seed), [], set()
    while len(rows) < n:
        t = phrase(rng.choice(sorted(TURLER)), rng, 0.1)
        if not 5 <= len(t) <= 26 or '"' in t or lower(t) in SINAV or lower(t) in seen:
            continue
        seen.add(lower(t))
        k = len(rows) % len(KALIP)
        en = rng.random() < 0.6
        rows.append({"id": f"{seed}-{len(rows):04d}", "yazi": t, "kalip": k, "dil": "en" if en else "tr", "istem": spell(KALIP[k][en].format(t))})
    out.mkdir(parents=True, exist_ok=True)
    (out / "istemler.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def read(out: Path) -> list[dict]:
    return [json.loads(x) for x in (out / "istemler.jsonl").read_text(encoding="utf-8").splitlines()]


def enough(near: list[list[float]]) -> bool:
    """Bu istem için yeter mi? Kesin doğru ve kesin yanlış bulundu; ya da üçü de doğru (kolay), beşi de yanlış (umutsuz)."""
    good, bad = sum(min(x) == 1 for x in near), sum(max(x) < 1 for x in near)
    return (good > 0 and bad > 0) or good >= 3 or len(near) >= 5


def topla(out: Path, lora: str, readers: list[str], steps: int, size: int, part: str) -> None:
    from safetensors.torch import save_file

    from ebruli.config import Config
    from ebruli.draw import Painter
    from ebruli.reader.train import Encoder, load
    from ebruli.reader.train import read as read_images
    from ebruli.sample import closeness

    f, (i, n) = out / "okuma.jsonl", map(int, part.split("/"))
    near: dict[str, list[list[float]]] = {}
    for r in map(json.loads, f.read_text(encoding="utf-8").splitlines()) if f.exists() else []:
        near.setdefault(r["id"], []).append(r["yakin"])
    rows = read(out)[i::n]
    p = Painter(Config().model, lora.split("+"), prompts=[r["istem"] for r in rows])
    enc, models = Encoder(), [load(lora=x) for x in readers]
    pairs = sum(any(min(x) == 1 for x in v) and any(max(x) < 1 for x in v) for v in near.values())
    for r in rows:
        have = near.setdefault(r["id"], [])
        while not enough(have):
            t, ad = time.time(), f"{r['id']}_{len(have)}"
            z = p.latents(r["istem"], 1000 * len(have) + 7, size, size, steps)
            im = p.image(z)
            got = [read_images(m, enc, dtype, [im])[0] for m, dtype in models]
            save_file({"z": z[0].half().cpu().contiguous()}, out / f"{ad}.safetensors")
            im.save(out / f"{ad}.webp", quality=88)
            have.append([round(closeness(r["yazi"], x), 3) for x in got])
            with open(f, "a", encoding="utf-8") as o:
                o.write(json.dumps({"ad": ad, "id": r["id"], "yazi": r["yazi"], "okunan": got, "yakin": have[-1]}, ensure_ascii=False) + "\n")
            print(f"{ad} {time.time() - t:.1f} sn {have[-1]} {r['yazi']} → {got[0]}", flush=True)
        pairs += any(min(x) == 1 for x in have) and any(max(x) < 1 for x in have)
        print(f"ÇİFT {pairs}", flush=True)


def ciz(out: Path, lora: str, seeds: int, steps: int, size: int, part: str) -> None:
    import torch
    from safetensors.torch import save_file

    from ebruli.config import Config
    from ebruli.draw import Painter

    p, (i, n) = Painter(Config().model, lora.split("+")), map(int, part.split("/"))
    for k in range(seeds):  # önce herkesin 1. tohumu: yarıda kalsa da istemler dengeli olur
        for r in read(out)[i::n]:
            f = out / f"{r['id']}_{k}.webp"
            if f.exists():
                continue
            t = time.time()
            z = p.latents(r["istem"], 1000 * k + 7, size, size, steps)
            if not torch.isfinite(z).all():
                raise RuntimeError(f"{f.stem}: bozuk sayı")
            save_file({"z": z[0].half().cpu().contiguous()}, f.with_suffix(".safetensors"))
            im = p.image(z)
            im.save(f.with_suffix(".tmp"), "WEBP", quality=90)
            f.with_suffix(".tmp").rename(f)
            print(f"{f.stem} {time.time() - t:.1f} sn", flush=True)


def oku(out: Path, loras: list[str], batch: int) -> None:
    from ebruli.reader.train import Encoder, load
    from ebruli.reader.train import read as read_images
    from ebruli.sample import closeness

    f = out / "okuma.jsonl"
    old = {r["ad"]: r for r in map(json.loads, f.read_text(encoding="utf-8").splitlines())} if f.exists() else {}
    want, enc = {r["id"]: r for r in read(out)}, Encoder()
    fs = [x for x in sorted(out.glob("*.webp")) if x.stem not in old]
    got: dict[str, list[str]] = {x.stem: [] for x in fs}
    for lora in loras if fs else []:
        model, dtype = load(lora=lora)
        for x, t in zip(fs, read_images(model, enc, dtype, fs, batch), strict=True):
            got[x.stem].append(t)
        del model
    for ad, ts in got.items():
        r = want[ad.split("_")[0]]
        old[ad] = {"ad": ad, "id": r["id"], "yazi": r["yazi"], "okunan": ts, "yakin": [round(closeness(r["yazi"], t), 3) for t in ts]}
    f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in old.values()), encoding="utf-8")
    by: dict[str, list[dict]] = {}
    for r in old.values():
        by.setdefault(r["id"], []).append(r)
    good = {k: sum(max(r["yakin"]) == 1 for r in v) for k, v in by.items()}
    both = sum(0 < good[k] < len(v) for k, v in by.items())
    print(f"görsel {len(old)}, doğru %{100 * sum(good.values()) / max(1, len(old)):.0f}; hem doğrusu hem yanlışı olan istem {both}/{len(by)}")
    for name, key in (("dil", lambda r: r["dil"]), ("kalıp", lambda r: KALIP[r["kalip"]][0])):
        c: dict[str, list[int]] = {}
        for k, v in by.items():
            x = c.setdefault(key(want[k]), [0, 0])
            x[0], x[1] = x[0] + good[k], x[1] + len(v)
        print(f"{name}:", ", ".join(f"{k} %{100 * a / b:.0f} ({b})" for k, (a, b) in sorted(c.items(), key=lambda q: -q[1][0] / q[1][1])))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("is_", metavar="is", choices=["istem", "ciz", "oku", "topla"])
    p.add_argument("out", type=Path)
    p.add_argument("--n", type=int, default=400)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--lora", default="")
    p.add_argument("--tohum", type=int, default=4)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--part", default="0/1")
    p.add_argument("--okuyucu", action="append", default=[])
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args()
    if a.is_ == "istem":
        istem(a.out, a.n, a.seed)
    elif a.is_ == "topla":
        topla(a.out, a.lora, a.okuyucu, a.steps, a.size, a.part)
    elif a.is_ == "ciz":
        ciz(a.out, a.lora, a.tohum, a.steps, a.size, a.part)
    else:
        oku(a.out, a.okuyucu, a.batch)


if __name__ == "__main__":
    main()
