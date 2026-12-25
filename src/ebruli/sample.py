"""Eğitilen LoRA ile görsel üretme ve sabit istemlerle taban modele karşı karşılaştırma."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from .config import Config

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


def generate(cfg: Config, lora: str | None, prompts: list[str], out: str, steps: int = 30, guidance: float = 4.0,
             size: int = 1024, seed: int = 42, compare: bool = False) -> list[Path]:
    from diffusers import ZImagePipeline

    pipe = ZImagePipeline.from_pretrained(cfg.model.id, revision=cfg.model.revision, torch_dtype=torch.bfloat16).to("cuda")
    if lora:
        pipe.load_lora_weights(lora)
    d, paths = Path(out), []
    d.mkdir(parents=True, exist_ok=True)

    def one(p: str) -> Image.Image:
        return pipe(prompt=p, height=size, width=size, num_inference_steps=steps, guidance_scale=guidance,
                    generator=torch.Generator("cuda").manual_seed(seed)).images[0]

    for i, p in enumerate(prompts):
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
        path.with_suffix(".txt").write_text(p + "\n", encoding="utf-8")
        paths.append(path)
    return paths
