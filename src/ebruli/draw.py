"""Hızlı çizim. diffusers koşullu ve koşulsuz geçişi tek yığında yapar; metin boyları farklı olduğundan dikkat maskesi gerekir, maske de
flash attention'ı kapatır. Burada iki geçiş ayrıdır, LoRA ağırlığa eritilir ve bloklar derlenir.

    p = Painter(Config().model, ["outputs/foto-768/last", "outputs/son-1024/last"])
    p.image(p.latents('Üzerinde "Açık" yazan tabela', seed=1))
"""

from __future__ import annotations

import gc
from collections.abc import Callable
from contextlib import nullcontext

import torch
from PIL import Image

from .config import ModelCfg
from .flow import predict, shift_sigma
from .model import DTYPE, encode_text, load_text, load_transformer, load_vae, scheduler_shift
from .t4 import fuse


class Painter:
    def __init__(self, m: ModelCfg, loras: list[str], compiled: bool = True, prompts: list[str] | None = None, avoid: str = "",
                 text: tuple | None = None):
        """`prompts` verilirse hepsi baştan kodlanır ve kodlayıcı silinir: 24 GB'lık karta model ve okuyucular birlikte sığar.
        `avoid`: uzak durulacak şeyler (olumsuz istem); insan geçen isteklerde kullanılır (kisi.py). `text`: hazır (tok, enc); govde.py."""
        self.turn = nullcontext()  # birden çok çizim kartı adım adım paylaşacaksa ortak nöbet (sunucu.py)
        self.tok, self.enc = text or load_text(m)
        self.known = {p: [encode_text(self.tok, self.enc, [p], 512)[0].cpu()] for p in dict.fromkeys(["", avoid, *(prompts or [])])}
        self.fixed = prompts is not None
        if self.fixed:
            self.enc = None
            gc.collect()
            torch.cuda.empty_cache()
        self.vae, self.net, self.shift = load_vae(m), load_transformer(m), scheduler_shift(m)
        for x in loras:
            fuse(self.net, x)
        if compiled:
            import torch._dynamo as dynamo

            dynamo.config.recompile_limit, dynamo.config.accumulated_recompile_limit = 128, 4096
            self.net.compile_repeated_blocks(dynamic=True)
        self.empty, self.avoid = self.encode(""), self.encode(avoid)

    def encode(self, prompt: str) -> list[torch.Tensor]:
        if self.enc is None:
            return [x.cuda() for x in self.known[prompt]]
        return encode_text(self.tok, self.enc, [prompt], 512)

    @torch.no_grad()
    def latents(self, prompt: str, seed: int, w: int = 1024, h: int = 1024, steps: int = 30, guidance: float = 4.0,
                peek: Callable[[int, torch.Tensor, torch.Tensor], bool] | None = None, state: tuple[int, torch.Tensor] | None = None,
                careful: bool = False, avoid: str | None = None) -> torch.Tensor | None:
        """x₀ latenti. `peek(adım, x₀ tahmini, x)` True dönerse çizim yarıda bırakılır ve None döner. `state`: (adım, x), oradan sürer.
        `avoid`: bu çizimin olumsuz istemi; verilirse `careful` yerine geçer."""
        with self.turn:
            text, bos = self.encode(prompt), self.avoid if careful else self.empty
            if avoid is not None:
                bos = self.encode(avoid)
            x = torch.randn(1, 16, h // 8, w // 8, generator=torch.Generator("cuda").manual_seed(seed), device="cuda")
            s = torch.cat([shift_sigma(torch.linspace(1, 1 / steps, steps), self.shift), torch.zeros(1)]).to(x)
        first, x = state or (0, x)
        for i in range(first, steps):
            with self.turn:
                a, b = s[i], s[i + 1]
                v = predict(self.net, x, a[None], text, DTYPE)
                v = v + guidance * (v - predict(self.net, x, a[None], bos, DTYPE))
                if peek and peek(i, x - a * v, x):
                    return None
                x = x + (b - a) * v
        return x

    @torch.no_grad()
    def image(self, z: torch.Tensor) -> Image.Image:
        c = self.vae.config
        if self.fixed:
            torch.cuda.empty_cache()
        x = self.vae.decode(z.float() / c.scaling_factor + c.shift_factor, return_dict=False)[0][0]
        return Image.fromarray(((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy())
