"""İş listesinden görsel çizer; modeller, ağırlıklar ve ayarlar aynı istem ve tohumla karşılaştırılsın diye.

    python scripts/ciz.py isler.json outputs/bakis

İş: {"ad", "istem", "lora" (yoksa taban model; "a+b" ikisi birden), "neg", "tohum", "w", "h", "adim", "guc" (LoRA gücü),
     "ac" (LoRA bu σ'nın altında açılır), "kapat" (bu σ'nın altında kapanır)}
"""

import json
import sys
import time
from pathlib import Path

import torch
from diffusers import ZImagePipeline

from ebruli.config import Config


def main(isler: str, out: str) -> None:
    o, c = Path(out), Config()
    o.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in json.loads(Path(isler).read_text(encoding="utf-8")) if not (o / f"{j['ad']}.webp").exists()]
    pipe = ZImagePipeline.from_pretrained(c.model.id, revision=c.model.revision, torch_dtype=torch.bfloat16).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    for lora in dict.fromkeys(j.get("lora") for j in jobs):
        names = [f"e{i}" for i in range(len(lora.split("+")))] if lora else []
        for n, x in zip(names, (lora or "").split("+"), strict=False):
            pipe.load_lora_weights(x, adapter_name=n)
        parts = [m for m in pipe.transformer.modules() if hasattr(m, "_disable_adapters")]
        for j in (j for j in jobs if j.get("lora") == lora):
            t0, on, off = time.time(), j.get("ac", 1.1), j.get("kapat", 0.0)
            if lora:
                pipe.set_adapters(names, [j.get("guc", 1.0)] * len(names))

            def switch(s, on=on, off=off, parts=parts):
                for m in parts:
                    m._disable_adapters = not off <= s < on

            def after(p, i, t, kw, switch=switch):
                switch(p.scheduler.sigmas[min(i + 1, len(p.scheduler.sigmas) - 1)].item())
                return kw

            switch(1.0)
            im = pipe(prompt=j["istem"], negative_prompt=j.get("neg", ""), height=j.get("h", 1024), width=j.get("w", 1024),
                      num_inference_steps=j.get("adim", 30), guidance_scale=j.get("cfg", 4.0), callback_on_step_end=after,
                      generator=torch.Generator("cuda").manual_seed(j.get("tohum", 42))).images[0]
            switch(on - 1e-6)
            im.save(o / f"{j['ad']}.webp", quality=93)
            print(f"{j['ad']} {time.time() - t0:.0f} sn", flush=True)
        if lora:
            pipe.unload_lora_weights()


if __name__ == "__main__":
    main(*sys.argv[1:3])
