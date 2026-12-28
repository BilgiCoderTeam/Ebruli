"""Eğitilen LoRA ile görsel üretme ve sabit istemlerle taban modele karşı karşılaştırma.

Yazılı istemde görsel birkaç kez çizilip okunabilir: 2. aşamada eğitimde geçmeyen yazılar tek denemede %39, üç denemede %63 doğru çıktı.
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from pathlib import Path

import torch
from PIL import Image

from .config import Config
from .eval_text import align, fold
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


def best_of(target: str, draw: Callable[[int], Image.Image], read: Callable[[Image.Image], list[str]], tries: int) -> tuple[Image.Image, int, float]:
    """Yazısı doğru çıkana kadar çizer; hiçbiri doğru değilse en yakınını verir. Dönen: görsel, kaçıncı deneme, yakınlık."""
    best = None
    for k in range(tries):
        im = draw(k)
        c = max(closeness(target, x) for x in read(im))
        if best is None or c > best[2]:
            best = (im, k + 1, c)
        if c == 1:
            break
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
             compare: bool = False, tries: int = 1, readers: list[str] | None = None, helper: str | None = None, hint: bool = True) -> list[Path]:
    """`tries` > 1: yazılı istemlerde `readers` (okuyucu LoRA'ları) ile okunur, biri tam okursa doğru sayılır. `helper`: istem yardımcısının LoRA'sı.
    `hint`: tırnaktaki yazının harfleri istemin sonuna eklenir (spell.py)."""
    from diffusers import ZImagePipeline

    full = expand_all(prompts, helper) if helper else prompts
    full = [spell(p) for p in full] if hint else full
    read = None
    if tries > 1 and readers:
        from .reader import train as reader

        enc, models = reader.Encoder(), [reader.load(lora=r) for r in readers]

        def read(im: Image.Image) -> list[str]:
            return [reader.read(m, enc, t, [im])[0] for m, t in models]

    pipe = ZImagePipeline.from_pretrained(cfg.model.id, revision=cfg.model.revision, torch_dtype=torch.bfloat16).to("cuda")
    if lora:
        pipe.load_lora_weights(lora)
    d, paths = Path(out), []
    d.mkdir(parents=True, exist_ok=True)

    def one(p: str, k: int = 0) -> Image.Image:
        return pipe(prompt=p, height=size, width=size, num_inference_steps=steps, guidance_scale=guidance,
                    generator=torch.Generator("cuda").manual_seed(seed + k)).images[0]

    for i, (short, p) in enumerate(zip(prompts, full, strict=True)):
        note, target = "", " ".join(a or b for a, b in QUOTED.findall(short))
        if read and target:
            img, k, c = best_of(target, lambda k, p=p: one(p, k), read, tries)
            note = f"yazı: {'doğru' if c == 1 else f'en yakını %{100 * c:.0f}'}, {k}. deneme\n"
        else:
            img = one(p)
        if compare and lora:
            pipe.disable_lora()
            base = one(p)
            pipe.enable_lora()
            both = Image.new("RGB", (size * 2, size))
            both.paste(base, (0, 0))
            both.paste(img, (size, 0))
            img = both
        path = d / f"{i:02d}.png"
        img.save(path)
        path.with_suffix(".txt").write_text(short + "\n" + (p + "\n" if p != short else "") + note, encoding="utf-8")
        paths.append(path)
    return paths
