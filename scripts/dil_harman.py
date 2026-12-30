"""Dil parçalarını karıştırır: payların toplamı 1. LoRA'lar yan yana konur, sonuç matematikçe aynıdır.

    python scripts/dil_harman.py outputs/harman outputs/dil3/son:0.4 outputs/dil5/son:0.3 outputs/dil7/son:0.3
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main(out: str, *parcalar: str) -> None:
    yol, pay = zip(*((Path(p), float(w)) for p, w in (x.rsplit(":", 1) for x in parcalar)), strict=True)
    sds = [load_file(p / "adapter_model.safetensors") for p in yol]
    cs = [json.loads((p / "adapter_config.json").read_text()) for p in yol]
    if any(c["lora_alpha"] != c["r"] for c in cs) or len({frozenset(s) for s in sds}) != 1 or abs(sum(pay) - 1) > 1e-6:
        raise ValueError("LoRA'lar aynı katmanlarda, alpha = rank ve payların toplamı 1 olmalı")
    c, d = {**cs[0], "r": sum(c["r"] for c in cs), "lora_alpha": sum(c["r"] for c in cs)}, Path(out)
    d.mkdir(parents=True, exist_ok=True)
    save_file({k: torch.cat([s[k] if ".lora_A." in k else w * s[k] for s, w in zip(sds, pay, strict=True)], dim=0 if ".lora_A." in k else 1).to(torch.bfloat16).contiguous()
               for k in sds[0]}, d / "adapter_model.safetensors", metadata={"format": "pt"})
    (d / "adapter_config.json").write_text(json.dumps(c, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
