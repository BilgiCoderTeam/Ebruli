"""Tercih verisi: modelin aynı istemle çizdiği görsellerden yazısı doğru ve yanlış olanlar (`scripts/ornekle.py`)."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file


def pairs(root: str | Path, split: str) -> list[tuple[str, Path, Path]]:
    """(istem, doğru, yanlış). Doğru: iki okuyucu da harfi harfine okudu. Yanlış: ikisi de okuyamadı. Arada kalanlar atılır."""
    root = Path(root)
    ask = {r["id"]: r["istem"] for r in map(json.loads, (root / "istemler.jsonl").read_text(encoding="utf-8").splitlines())}
    by: dict[str, tuple[list, list]] = defaultdict(lambda: ([], []))
    for r in map(json.loads, (root / "okuma.jsonl").read_text(encoding="utf-8").splitlines()):
        f = root / f"{r['ad']}.safetensors"
        if f.exists() and (min(r["yakin"]) == 1 or max(r["yakin"]) < 1):
            by[r["id"]][min(r["yakin"]) < 1].append(f)
    held = {k: int(hashlib.sha256(k.encode()).hexdigest(), 16) % 10 == 0 for k in by}  # istemlerin onda biri ölçüme ayrılır
    return [(ask[k], w, x) for k, (good, bad) in sorted(by.items()) if held[k] == (split == "val") for w in good for x in bad]


class Preferred:
    """İstem başına eşit: çok çifti olan istem öne çıkmasın."""

    def __init__(self, root: str | Path, split: str):
        self.by: dict[str, list] = defaultdict(list)
        for p in pairs(root, split):
            self.by[p[0]].append(p)
        self.keys = sorted(self.by)

    def __call__(self, rng: random.Random) -> dict:
        cap, good, bad = rng.choice(self.by[rng.choice(self.keys)])
        z, worse = (load_file(f)["z"].float() for f in (good, bad))
        return {"z": z, "worse": worse, "caption": cap, "ref": None, "source": "tercih", "mask": None}


def worse_of(b: dict) -> torch.Tensor | None:
    return None if b["worse"][0] is None else b["worse"][0][None]
