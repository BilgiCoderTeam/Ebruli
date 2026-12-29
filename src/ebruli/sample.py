"""Eğitilen LoRA ile görsel üretme ve sabit istemlerle taban modele karşı karşılaştırma.

Yazılı istemde görsel birkaç kez çizilip okunabilir: 2. aşamada eğitimde geçmeyen yazılar tek denemede %39, üç denemede %63 doğru çıktı.
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from .config import Config
from .eval_text import align, fold
from .isaret import kaydet
from .kisi import UZAK, kisi_var
from .prompt.pairs import QUOTED
from .spell import spell

PROMPTS = [
    "İnce belli bardakta demli bir çay, arkada Boğaz manzarası, gün batımı",
    "Kapadokya'da peribacalarının üzerinde uçan rengârenk sıcak hava balonları, sabah ışığı",
    "Mavi ve kırmızı desenli İznik çinisi tabak, yakın çekim",
    "Yağmurlu bir akşam İstiklal Caddesi'nde ilerleyen kırmızı nostaljik tramvay",
    'Üzerinde "Işıklı Şehir" yazan ahşap bir dükkân tabelası',
    'Beyaz zemin üzerine siyah harflerle "Çiğdem\'in Fırını" yazısı',
    "Ebru sanatıyla yapılmış lale deseni, su üzerinde renkli boyalar",
    "Bakır cezvede köpüklü Türk kahvesi ve yanında lokum",
]


def closeness(target: str, got: str) -> float:
    """1: harfi harfine aynı. Eksik, yanlış ve fazla harflerin hepsi düşürür."""
    t, o = fold(target), fold(got)
    return 1.0 if t == o else 1 - sum(x != y for x, y in align(t, o)) / max(1, len(t), len(o))


def best_of(target: str, sketch: Callable[[int], tuple[Image.Image, Any]], finish: Callable[[Any], Image.Image],
            read: Callable[[Image.Image], list[str]], tries: int) -> tuple[Image.Image, int, float]:
    """Yazısı doğru çıkana kadar çizer; hiçbiri doğru değilse en yakınını verir. Dönen: görsel, kaçıncı deneme, yakınlık.

    `sketch(k)` yarıya kadar çizer (ön izleme, devam bilgisi), `finish` tamamlar. Yazı yarıda belli olur (45 çizimin 45'inde karar sonla aynıydı):
    yanlış başlayan tamamlanmaz. Toplam iş `tries` tam çizimi geçmez.
    """
    def score(im: Image.Image) -> float:
        return max(closeness(target, x) for x in read(im))

    best, drafts, half, k = None, [], 0, 0  # half: harcanan yarım çizim
    while half + 2 <= 2 * tries:  # sonuncuyu tamamlamaya da yer kalmalı
        im, state = sketch(k)
        c, k, half = score(im), k + 1, half + 1
        if c < 1:
            drafts.append((c, k, state))
            continue
        im, half = finish(state), half + 1
        c = score(im)
        if best is None or c > best[2]:
            best = (im, k, c)
        if c == 1:
            return best
    if drafts:
        c, n, state = max(drafts, key=lambda x: x[0])
        if best is None or c > best[2]:
            im = finish(state)
            c = score(im)
            if best is None or c > best[2]:
                best = (im, n, c)
    return best


def expand_all(prompts: list[str], lora: str) -> list[str]:
    """Kısa Türkçe istemler → İngilizce tarifler. Yardımcı model işini bitirince bellekten çıkar."""
    from .prompt.expand import Bilge, expand

    b = Bilge(lora)
    out = [expand(p, b) for p in prompts]
    del b
    gc.collect()
    torch.cuda.empty_cache()
    return out


def generate(cfg: Config, lora: str | None, prompts: list[str], out: str, steps: int = 30, guidance: float = 4.0, size: int = 1024, seed: int = 42,
             compare: bool = False, tries: int = 1, readers: list[str] | None = None, helper: str | None = None, hint: bool = True,
             dil: str | None = None) -> list[Path]:
    """`lora`: birden çoksa a+b.
    `tries` > 1: yazılı istemlerde `readers` (okuyucu LoRA'ları) ile okunur, biri tam okursa doğru sayılır. `helper`: istem yardımcısının LoRA'sı.
    `dil`: dil parçasının LoRA'sı; kısa Türkçe isteği modelin kendi metin kodlayıcısı İngilizceye döker (dil.py).
    `hint`: tırnaktaki yazının harfleri istemin sonuna eklenir (spell.py)."""
    from .draw import Painter

    if dil and helper:
        raise ValueError("dil ve helper aynı işi yapar: birini seçin")
    if dil:
        from .dil import think_all

        full = think_all(cfg.model, dil, prompts)
    else:
        full = expand_all(prompts, helper) if helper else prompts
    full = [spell(p) for p in full] if hint else full
    read = None
    if tries > 1 and readers:
        from .reader import train as reader

        enc, models = reader.Encoder(), [reader.load(lora=r) for r in readers]

        def read(im: Image.Image) -> list[str]:
            return [reader.read(m, enc, t, [im])[0] for m, t in models]

    d, paths = Path(out), []
    d.mkdir(parents=True, exist_ok=True)
    loras = lora.split("+") if lora else []
    base = []
    if compare and loras:
        p0 = Painter(cfg.model, [], prompts=full)
        base = [p0.image(p0.latents(p, seed, size, size, steps, guidance)) for p in full]
        del p0
        gc.collect()
        torch.cuda.empty_cache()
    painter = Painter(cfg.model, loras, prompts=full, avoid=UZAK)

    def one(p: str) -> Image.Image:
        return painter.image(painter.latents(p, seed, size, size, steps, guidance, careful=kisi_var(p)))

    def sketch(p: str, k: int) -> tuple[Image.Image, Any]:
        got = []

        def peek(i: int, x0: torch.Tensor, x: torch.Tensor) -> bool:
            if i == steps // 2:
                got.extend((x0, (i, x)))
            return bool(got)

        painter.latents(p, seed + k, size, size, steps, guidance, peek, careful=kisi_var(p))
        return painter.image(got[0]), got[1]

    def finish(p: str, state: Any) -> Image.Image:
        return painter.image(painter.latents(p, seed, size, size, steps, guidance, state=state, careful=kisi_var(p)))

    for i, (short, p) in enumerate(zip(prompts, full, strict=True)):
        note, target = "", " ".join(a or b for a, b in QUOTED.findall(short))
        if read and target:
            img, k, c = best_of(target, partial(sketch, p), partial(finish, p), read, tries)
            note = f"yazı: {'doğru' if c == 1 else f'en yakını %{100 * c:.0f}'}, {k}. deneme\n"
        else:
            img = one(p)
        if base:
            both = Image.new("RGB", (size * 2, size))
            both.paste(base[i], (0, 0))
            both.paste(img, (size, 0))
            img = both
        path = d / f"{i:02d}.png"
        kaydet(img, path)
        path.with_suffix(".txt").write_text(short + "\n" + (p + "\n" if p != short else "") + note, encoding="utf-8")
        paths.append(path)
    return paths
