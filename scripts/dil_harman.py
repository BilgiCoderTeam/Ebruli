"""İki dil parçasını karıştırır: (1-p)·A + p·B. LoRA'lar yan yana konur, sonuç matematikçe aynıdır.

    python scripts/dil_harman.py outputs/dil3/son outputs/dil5/son 0.4 outputs/harman
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main(a: str, b: str, pay: str, out: str) -> None:
    x, y = (load_file(Path(p) / "adapter_model.safetensors") for p in (a, b))
    c = json.loads((Path(a) / "adapter_config.json").read_text())
    if c["lora_alpha"] != c["r"] or set(x) != set(y):
        raise ValueError("LoRA'lar aynı katmanlarda ve alpha = rank olmalı")
    c["r"] = c["lora_alpha"] = 2 * c["r"]
    p, d = float(pay), Path(out)
    d.mkdir(parents=True, exist_ok=True)
    save_file({k: torch.cat([x[k], y[k]] if ".lora_A." in k else [(1 - p) * x[k], p * y[k]], dim=0 if ".lora_A." in k else 1).contiguous() for k in x},
              d / "adapter_model.safetensors", metadata={"format": "pt"})
    (d / "adapter_config.json").write_text(json.dumps(c, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
