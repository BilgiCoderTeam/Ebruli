"""Eğitim verisi: kaynak ağırlıklı seçim, açıklama çeşitlemesi, kovaya göre yığın."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Iterator

import torch
from safetensors.torch import load_file
from torch.utils.data import Dataset, Sampler

from ..config import Config
from .buckets import buckets, nearest
from .caption import load as load_captions
from .latents import latent_path
from .manifest import Record, read


def pick_caption(r: Record, rng: random.Random, dropout: float, english: float) -> str:
    """Aynı görsel her seferinde aynı cümleyle gelmesin: ezberlemeyi zorlaştırır."""
    if rng.random() < dropout:
        return ""
    if r.en and rng.random() < english:
        return rng.choice(r.en)
    c = rng.choice(r.tr)
    parts = c.split(". ")
    if len(parts) > 2 and rng.random() < 0.3:  # uzun açıklamanın başını kullan: kısa istemlere de uysun
        c = ". ".join(parts[: rng.randint(1, len(parts) - 1)]).rstrip(".") + "."
    return c


class LatentDataset(Dataset):
    def __init__(self, cfg: Config, split: str):
        self.cfg, self.split = cfg, split
        self.rows = [r for r in read(cfg.data.manifest)
                     if r.split == split and (r.commercial or not cfg.data.commercial_only)
                     and cfg.data.weights.get(r.source, 1.0) > 0 and latent_path(cfg, r.id).exists()]
        if not self.rows:
            raise RuntimeError(f"{split} için hazır latent yok: önce `ebruli latents` çalıştırın")
        better = load_captions(cfg.data.captions)
        for r in self.rows:  # görsele özgü açıklama öne; "cezve fotoğrafı" kalıbından biri kısa istemler için kalır
            if r.id in better:
                r.tr = better[r.id] + r.tr[:1]
        opts = buckets(cfg.data.resolution)
        self.bucket = [nearest(r.width, r.height, opts) for r in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, key: tuple[int, int]) -> dict:
        i, seed = key
        r, d = self.rows[i], self.cfg.data
        # Diskteki dtype korunur (genelde fp16): CPU->GPU veri trafiği yarıya iner, float cast GPU'da yapılır.
        z = load_file(latent_path(self.cfg, r.id))["z"]
        cap = r.tr[0] if self.split == "val" else pick_caption(r, random.Random(seed), d.caption_dropout, d.english_prob)
        return {"z": z, "caption": cap, "source": r.source}


class BucketSampler(Sampler):
    """Her yığın tek kovadan. Kaynak ağırlığı küçük ama önemli kaynakları (Türk kültürü, yazı) öne çıkarır.

    Adım numarasından türetilir: eğitim `start` adımından sürdürülünce aynı sıra devam eder.
    """

    def __init__(self, ds: LatentDataset, batch: int, batches: int, seed: int, start: int = 0):
        if batch < 1:
            raise ValueError("batch en az 1 olmalı")
        self.ds, self.batch, self.batches, self.seed, self.start = ds, batch, batches, seed, max(0, start)
        count: dict[str, int] = defaultdict(int)
        for r in ds.rows:
            count[r.source] += 1
        w = ds.cfg.data.weights
        self.members: dict[tuple[int, int], list[int]] = defaultdict(list)
        self.cum: dict[tuple[int, int], list[float]] = defaultdict(list)
        for i, (r, b) in enumerate(zip(ds.rows, ds.bucket, strict=True)):
            # weights verildiyse kaynağın toplam payıdır; verilmediyse örnekler eşittir
            p = w.get(r.source, 1.0) / count[r.source] if w else 1.0
            self.members[b].append(i)
            self.cum[b].append((self.cum[b][-1] if self.cum[b] else 0.0) + p)
        self.keys = sorted(self.members)
        self.key_w = [self.cum[k][-1] for k in self.keys]

    def __len__(self) -> int:
        return max(0, self.batches - self.start)

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        for step in range(self.start, self.batches):
            rng = random.Random(f"{self.seed}-{step}")
            b = rng.choices(self.keys, self.key_w)[0]
            idx = rng.choices(self.members[b], cum_weights=self.cum[b], k=self.batch)
            yield [(i, rng.getrandbits(48)) for i in idx]


def collate(items: list[dict]) -> dict:
    return {"z": torch.stack([x["z"] for x in items]), "caption": [x["caption"] for x in items], "source": [x["source"] for x in items]}
