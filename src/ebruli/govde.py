"""Tek Qwen3 gövdesi iki iş yapar: isteği yorumlar (dil LoRA'sı açık) ve çizim için metni kodlar (LoRA kapalı). Ayrı kopya tutulmaz, ~8 GB kazanılır.

Birden çok dil parçası yüklenebilir: tırnaklı yazı varsa bir parça, yoksa öteki (docs/dil-dersi.md: karışım yazıda geriledi, 23/27 → 16/27).
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch

from .config import ModelCfg
from .dil import think
from .prompt.pairs import QUOTED


class Govde:
    def __init__(self, m: ModelCfg, yazisiz: str, yazili: str = ""):
        from transformers import AutoTokenizer, Qwen3Model

        self.tok = AutoTokenizer.from_pretrained(m.id, revision=m.revision, subfolder="tokenizer")
        tam = Qwen3Model.from_pretrained(m.id, revision=m.revision, subfolder="text_encoder", torch_dtype=torch.bfloat16)
        self.tam = tam.cuda().eval().requires_grad_(False)
        self.acik: str | None = None
        self.yazili = "yazili" if yazili else "yazisiz"
        for ad, yol in (("yazisiz", yazisiz), ("yazili", yazili)):
            if yol:
                self._tak(ad, Path(yol))
        # Boru hattı hidden_states[-2] kullanır: metin kodlarken son katman ve norm yok
        self.metin = copy.copy(self.tam)
        self.metin._modules = dict(self.tam._modules)
        self.metin._modules["layers"] = torch.nn.ModuleList(self.tam.layers[:-1])
        self.metin._modules["norm"] = torch.nn.Identity()

    def _tak(self, ad: str, yol: Path) -> None:
        import json

        from safetensors.torch import load_file

        c = json.loads((yol / "adapter_config.json").read_text())
        if c["lora_alpha"] != c["r"]:
            raise ValueError("alpha = rank olmalı")
        sd = load_file(yol / "adapter_model.safetensors", device="cuda")
        for k in [k for k in sd if k.endswith(".lora_A.weight")]:
            a, b = sd[k].to(torch.bfloat16), sd[k.replace(".lora_A.", ".lora_B.")].to(torch.bfloat16)

            def ekle(_m, x, y, a=a, b=b):
                return y + (x[0] @ a.T) @ b.T if self.acik == ad else y

            self.tam.get_submodule(k.removesuffix(".lora_A.weight").removeprefix("base_model.model.")).register_forward_hook(ekle)

    def yorumla(self, istek: str) -> str:
        self.acik = self.yazili if QUOTED.search(istek) else "yazisiz"
        try:
            return think(self.tok, self.tam, istek)
        finally:
            self.acik = None
