"""Eğitimin ara sonucunu göstermek için aynı 12 istem: taban model, 2. aşama ve verilen yeni LoRA yan yana (1024 px, aynı tohum).

    python scripts/ara_ornek.py outputs/son-768/last outputs/ara-son
"""

import sys
from pathlib import Path

import torch
from diffusers import ZImagePipeline
from PIL import Image

from ebruli.config import Config
from ebruli.sample import PROMPTS

EK = ["van kedisi", "Simit satan bir sokak satıcısı", 'Taş duvarda asılı ahşap bir tabela, üzerinde "Günaydın Halil" yazısı',
      'Vitrin camında "Açığız" yazan kırmızı neon tabela']


def main(yeni: str, out: str) -> None:
    o, c = Path(out), Config()
    o.mkdir(parents=True, exist_ok=True)
    pipe = ZImagePipeline.from_pretrained(c.model.id, revision=c.model.revision, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for ad, lora in (("yeni", yeni), ("taban", None), ("asama2", "outputs/lora-1024/last")):
        if lora:
            pipe.load_lora_weights(lora)
        for i, p in enumerate(PROMPTS + EK):
            if not (f := o / f"{ad}-{i:02d}.webp").exists():
                g = torch.Generator("cuda").manual_seed(42)
                img: Image.Image = pipe(prompt=p, height=1024, width=1024, num_inference_steps=30, guidance_scale=4.0, generator=g).images[0]
                img.save(f, quality=93)
                print(f.name, flush=True)
        if lora:
            pipe.unload_lora_weights()


if __name__ == "__main__":
    main(*sys.argv[1:3])
