"""bf16'sı olmayan 16 GB'lık kartta (Colab'ın ücretsiz T4'ü) çizim.

    python -m ebruli.t4 isler.json outputs/bakis --lora outputs/foto-768/last+outputs/son-1024/secilen

Z-Image fp16'da simsiyah çıkar: katmanların içindeki sayılar fp16'nın sınırını (65.504) aşar. Taşan her yerin hemen ardında RMSNorm var ve RMSNorm
ölçekten etkilenmez: girişi küçültüp normun eps'ini de aynı oranda küçültmek taşmayı önler, sonucu değiştirmez.
Belleğe sığması için sıra: metinler kodlanır, kodlayıcı silinir → model çizer → VAE işlemcide açar (çizim sürerken).

İş: {"ad", "istem", "neg", "tohum", "w", "h", "adim", "cfg"}; `eval_text` klasörü de verilebilir (istemler.jsonl).
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import Config, ModelCfg
from .model import LORA, encode_text, load_text
from .spell import spell

DOWN, GATE = 1 / 32, 1 / 4096


@torch.no_grad()
def fuse(net, path: str) -> int:
    """LoRA'yı ağırlığa ekler; çarpım fp32'de. Dönen: katman sayısı."""
    from safetensors.torch import load_file

    sd = load_file(Path(path) / LORA)
    names = [k.removesuffix(".lora_A.weight") for k in sd if k.endswith(".lora_A.weight")]
    for n in names:
        w = net.get_submodule(n.removeprefix("transformer.")).weight
        a, b = (sd[f"{n}.lora_{x}.weight"].to(w.device).float() for x in "AB")
        w.copy_((w.float() + b @ a).to(w.dtype))
    return len(names)


@torch.no_grad()
def make_fp16_safe(net) -> int:
    n = 0
    for m in net.modules():
        if type(m).__name__ != "ZImageTransformerBlock":
            continue
        a, f = m.attention, m.feed_forward
        m.attention_norm1.weight.mul_(DOWN)  # q, k, v birlikte küçülür
        a.to_out[0].weight.mul_(DOWN)
        f._forward_silu_gating = lambda x1, x3: F.silu(x1) * (x3 * GATE)
        f.w2.weight.mul_(DOWN)
        for norm, s in ((a.norm_q, DOWN), (a.norm_k, DOWN), (m.attention_norm2, DOWN * DOWN), (m.ffn_norm2, GATE * DOWN)):
            norm.eps *= s * s
        n += 1
    return n


def load_transformer(m: ModelCfg, loras: list[str]):
    from diffusers import ZImageTransformer2DModel

    net = ZImageTransformer2DModel.from_pretrained(m.id, revision=m.revision, subfolder="transformer", torch_dtype=torch.float16)
    net = net.to("cuda").requires_grad_(False)
    for x in loras:
        fuse(net, x)
    make_fp16_safe(net)
    return net


@torch.no_grad()
def encode_all(m: ModelCfg, prompts: list[str]) -> dict[str, torch.Tensor]:
    tok, enc = load_text(m)
    out = {p: encode_text(tok, enc, [p], 512)[0].half().cpu() for p in dict.fromkeys(prompts)}
    del enc
    gc.collect()
    torch.cuda.empty_cache()
    return out


def peek(steps: set[int], keep: Callable[[int, torch.Tensor], None]) -> Callable:
    """Çizim sürerken `steps` adımlarında "şu an bitse ne çıkardı"yı verir: x₀ = x_σ − σ·v; v, iki adımın farkından bulunur."""
    last: dict = {}

    def after(p, i, t, kw):
        x, sg = kw["latents"], p.scheduler.sigmas
        if i in steps:
            v = (x - last["x"]) / (sg[i + 1] - sg[i]).item()
            keep(i, last["x"] - sg[i].item() * v)
        last["x"] = x.clone()
        return kw

    return after


def draw(jobs: list[dict], out: Path, loras: list[str], hint: bool = False, on: tuple[int, ...] = (), latent: bool = False) -> None:
    from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, ZImagePipeline
    from diffusers.image_processor import VaeImageProcessor
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    jobs = [j for j in jobs if not (out / f"{j['ad']}.webp").exists()]
    if not jobs:
        return
    m = Config().model
    ask = {j["ad"]: spell(j["istem"]) if hint else j["istem"] for j in jobs}
    emb = encode_all(m, [*ask.values(), *(j.get("neg", "") for j in jobs)])
    net = load_transformer(m, loras)
    sch = FlowMatchEulerDiscreteScheduler.from_pretrained(m.id, revision=m.revision, subfolder="scheduler")
    vae = AutoencoderKL.from_pretrained(m.id, revision=m.revision, subfolder="vae", torch_dtype=torch.float32).eval()
    pipe = ZImagePipeline(scheduler=sch, vae=vae, text_encoder=None, tokenizer=None, transformer=net)
    pipe.set_progress_bar_config(disable=True)

    @torch.no_grad()
    def save(z: torch.Tensor, name: str) -> None:
        x = vae.decode(z.float() / vae.config.scaling_factor + vae.config.shift_factor, return_dict=False)[0]
        tmp = out / f".{name}.webp"
        VaeImageProcessor(vae_scale_factor=16).postprocess(x, output_type="pil")[0].save(tmp, quality=93)
        tmp.rename(out / f"{name}.webp")

    with ThreadPoolExecutor(1) as pool:
        todo = []
        for j in jobs:
            t, peeks = time.time(), {}
            z = pipe(prompt_embeds=[emb[ask[j["ad"]]].cuda()], negative_prompt_embeds=[emb[j.get("neg", "")].cuda()], height=j.get("h", 1024),
                     width=j.get("w", 1024), num_inference_steps=j.get("adim", 30), guidance_scale=j.get("cfg", 4.0),
                     generator=torch.Generator("cuda").manual_seed(j.get("tohum", 42)), output_type="latent",
                     callback_on_step_end=peek(set(on), lambda i, z, peeks=peeks: peeks.update({i: z.cpu()})) if on else None).images
            if not torch.isfinite(z).all():
                raise RuntimeError(f"{j['ad']}: fp16 taştı")
            todo += [pool.submit(save, x, f"{j['ad']}@{i}") for i, x in peeks.items()]
            if latent:  # tercih eğitimi için
                save_file({"z": z[0].half().cpu().contiguous()}, out / f"{j['ad']}.safetensors")
            todo.append(pool.submit(save, z.cpu(), j["ad"]))
            print(f"{j['ad']} {time.time() - t:.0f} sn", flush=True)
        for x in todo:
            x.result()


def read_jobs(p: Path) -> list[dict]:
    if p.is_dir():
        rows = [json.loads(x) for x in (p / "istemler.jsonl").read_text(encoding="utf-8").splitlines()]
        return [{"ad": r["id"], "istem": r["istem"], "tohum": r["tohum"]} for r in rows]
    return json.loads(p.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="16 GB'lık, bf16'sız kartta çizim")
    p.add_argument("isler", type=Path, help="iş listesi (json) ya da harf sınavı klasörü")
    p.add_argument("out", type=Path)
    p.add_argument("--lora", default="", help="birden çoksa + ile")
    p.add_argument("--part", default="0/1")
    p.add_argument("--ipucu", action="store_true", help="yazının harfleri istemin sonuna tek tek eklenir")
    p.add_argument("--on", default="", help="bu adımlarda ön izleme de kaydet, ör. 10,15,20")
    p.add_argument("--latent", action="store_true", help="x₀ latentini de kaydet")
    a = p.parse_args(argv)
    i, n = map(int, a.part.split("/"))
    draw(read_jobs(a.isler)[i::n], a.out, [x for x in a.lora.split("+") if x], a.ipucu, tuple(map(int, filter(None, a.on.split(",")))), a.latent)
    print("T4 BITTI", flush=True)


if __name__ == "__main__":
    main()
