"""İstem listesini hızlı çiziciyle çizer: python scripts/sinavla.py isler.json|sınav klasörü çıktı --lora a+b [--ipucu] [--steps 30]"""
import argparse
from pathlib import Path

from ebruli.config import Config
from ebruli.draw import Painter
from ebruli.spell import spell
from ebruli.t4 import read_jobs

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("isler", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--lora", default="")
    p.add_argument("--ipucu", action="store_true")
    p.add_argument("--steps", type=int, default=30)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [{**j, "istem": spell(j["istem"]) if a.ipucu else j["istem"]} for j in read_jobs(a.isler) if not (a.out / f"{j['ad']}.webp").exists()]
    if jobs:
        d = Painter(Config().model, [x for x in a.lora.split("+") if x], prompts=[j["istem"] for j in jobs])
        for j in jobs:
            d.image(d.latents(j["istem"], j["tohum"], steps=a.steps)).save(a.out / f"{j['ad']}.webp", quality=93)
            print(j["ad"], flush=True)
