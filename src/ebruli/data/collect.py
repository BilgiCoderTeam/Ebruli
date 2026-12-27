"""Kaynaktan topla → indir → süz → kopyaları at → manifest'e yaz. Yarıda kesilirse kaldığı yerden sürer."""

from __future__ import annotations

import io
import itertools
import os
import re
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

from .manifest import Deduper, Record, append, dhash, read
from .sources import SOURCES, SYNTHETIC, USER_AGENT, Raw

Image.MAX_IMAGE_PIXELS = 120_000_000
MAX_BYTES = 40 * 1024 * 1024
STORE_SIDE = 1536
# Büyük/küçük harf duyarsız aramada "i", "ı" ve "İ" ile eşleşir ve İngilizceyi Türkçe sayardı: harfler ayrı aranır
TR_LETTER = re.compile(r"[ıİğĞşŞçÇöÖüÜ]")
TR_WORD = re.compile(r"\b(bir|ve|ile|bu|için|olan|üzerinde|yanında|resim|fotoğraf\w*|adam|kadın)\b", re.I)
# Kalıp girişler her örnekte tekrar edince model bunları ezberler
LEAD = re.compile(r"^(bu )?(resim(de)?|görüntü(de)?|görsel(de)?|fotoğraf(ta)?)\s*,?\s*(?=\S+)", re.I)


def clean_caption(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    # Yalnız bütünü tırnak içindeyse aç. Baştaki ya da sondaki tırnağı tek taraflı silmek `"Hoş geldiniz" yazan tabela` gibi
    # yazı tariflerini bozuyordu: text_tr'nin %50'si, yazi_sahne'nin %42'si öyle eğitildi (DEVLOG, 27 Aralık 2026)
    if len(s) > 1 and s[0] == s[-1] == '"' and s.count('"') == 2:
        s = s[1:-1].strip()
    elif s.count('"') % 2:  # eşi olmayan tırnak hiçbir şeyi göstermez
        s = s.replace('"', "")
    m = LEAD.match(s)
    # "Resimde bir masa var." → "Bir masa var." ; "Görüntü ... gösteriyor" özne ister, olduğu gibi kalır
    if m and m.group(0).lower().rstrip(" ,").endswith(("de", "ta")):
        s = s[m.end():]
        s = s[:1].replace("i", "İ").upper() + s[1:]
    return s


def caption_ok(s: str) -> bool:
    return 6 <= len(s) <= 2400 and bool(TR_LETTER.search(s) or TR_WORD.search(s)) and "http" not in s and len(set(s.split())) > 0.3 * len(s.split())


def _fetch(url: str) -> Image.Image:
    import requests

    for wait in (3, 10, 30, 0):
        r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30, stream=True)
        if r.status_code not in (429, 503) or not wait:
            break
        r.close()
        after = r.headers.get("Retry-After", "")
        wait = int(after) if after.isdigit() else wait
        if wait > 60:
            raise ValueError("site uzun süre beklememizi istiyor")  # ısrar etme, bu görseli geç
        time.sleep(wait)
    with r:
        r.raise_for_status()
        buf = io.BytesIO()
        for part in r.iter_content(1 << 16):
            buf.write(part)
            if buf.tell() > MAX_BYTES:
                raise ValueError("çok büyük")
    return Image.open(buf)


def _prepare(raw: Raw, min_side: int) -> tuple[Raw, Image.Image | None, str]:
    raw.tr = [c for c in map(clean_caption, raw.tr) if caption_ok(c)]
    if not raw.tr:
        return raw, None, "açıklama"
    try:
        img = raw.image if raw.image is not None else _fetch(raw.url)
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "P"):
            rgba = img.convert("RGBA")
            img = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
        img = img.convert("RGB")
    except Exception:  # noqa: BLE001 - tek bozuk görsel toplamayı durdurmasın
        return raw, None, "indirme"
    if min(img.size) < min_side:
        return raw, None, "küçük"
    if max(img.size) / min(img.size) > 2.5:
        return raw, None, "oran"
    if max(img.size) > STORE_SIDE:
        img.thumbnail((STORE_SIDE, STORE_SIDE), Image.Resampling.LANCZOS)
    return raw, img, ""


def collect(source: str, limit: int, root: str, manifest: str, seed: int = 0, min_side: int = 512,
            workers: int = 16, min_free_gb: float = 10) -> Counter:
    if source.startswith("commons") or source == "ebru":
        workers = min(workers, 3)  # Wikimedia hızlı indirmeyi 429 ile geri çevirir
    stats: Counter = Counter()
    dedup, have = Deduper(), set()
    if Path(manifest).exists():
        for r in read(manifest):
            have.add(r.id)
            stats["var"] += r.source == source
            if r.phash and r.source not in SYNTHETIC:
                dedup.seen(r.phash)
    out = Path(root) / "images" / source
    out.mkdir(parents=True, exist_ok=True)
    it = SOURCES[source](seed=seed)
    with ThreadPoolExecutor(workers) as pool:
        while stats["var"] + stats["eklendi"] < limit:
            if shutil.disk_usage(root).free < min_free_gb * 1e9:
                stats["disk_doldu"] = 1
                break
            batch = [r for r in itertools.islice(it, workers * 4)]
            if not batch:
                break
            fresh = [r for r in batch if f"{source}:{r.id}" not in have]
            new = []
            for raw, img, why in pool.map(lambda r: _prepare(r, min_side), fresh):
                if img is None:
                    stats[f"atıldı_{why}"] += 1
                    continue
                h = dhash(img)
                if source not in SYNTHETIC and dedup.seen(h):
                    stats["atıldı_kopya"] += 1
                    continue
                if stats["var"] + stats["eklendi"] >= limit:
                    break
                rid = f"{source}:{raw.id}"
                name = re.sub(r"[^\w.-]", "_", raw.id)[:120]
                path = out / name[:2] / f"{name}.jpg"
                path.parent.mkdir(exist_ok=True)
                img.save(path, quality=93, subsampling=0)
                new.append(Record(rid, source, str(path.relative_to(root)), *img.size, raw.tr, raw.en, raw.license,
                                  raw.commercial, raw.attribution, h, raw.group))
                have.add(rid)
                stats["eklendi"] += 1
            append(manifest, new)
            print(f"\r{source}: {stats['var'] + stats['eklendi']}/{limit}", end="", flush=True)
    print()
    return stats


def merge(extra: str, root: str, manifest: str) -> Counter:
    """Başka makinede toplanmış klasörü (`extra/manifest.jsonl` + `extra/images`) ana veriye katar. Var olan ve kopya görseller atlanır."""
    stats: Counter = Counter()
    dedup, have = Deduper(), set()
    for r in read(manifest):
        have.add(r.id)
        if r.phash and r.source not in SYNTHETIC:
            dedup.seen(r.phash)
    new = []
    for r in read(Path(extra) / "manifest.jsonl"):
        src, dst = Path(extra) / r.image, Path(root) / r.image
        why = "var" if r.id in have else "görsel_yok" if not src.exists() else "kopya" if r.source not in SYNTHETIC and dedup.seen(r.phash) else ""
        stats[why or "eklendi"] += 1
        if not why:
            dst.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(src, dst)  # aynı diskteyse yer kaplamasın
            except OSError:
                shutil.copyfile(src, dst)
            new.append(r)
    append(manifest, new)
    return stats


def report(manifest: str) -> str:
    rows, by = 0, {}
    for r in read(manifest):
        rows += 1
        c = by.setdefault(r.source, Counter())
        c[r.split] += 1
        c["ticari"] += r.commercial
        c["harf"] += len(r.tr[0])
    lines = [f"toplam {rows}"]
    for s, c in sorted(by.items()):
        n = c["train"] + c["val"]
        lines.append(f"{s:<14} train {c['train']:>7}  val {c['val']:>5}  ticari %{100 * c['ticari'] // n:<3} ort. açıklama {c['harf'] // n} harf")
    return "\n".join(lines)
