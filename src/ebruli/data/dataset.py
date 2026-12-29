"""Eğitim verisi: kaynak ağırlıklı seçim, açıklama çeşitlemesi, kovaya göre yığın."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors.torch import load_file
from torch.utils.data import Dataset, Sampler

from ..config import Config
from ..spell import spell
from .buckets import buckets, nearest
from .caption import load as load_captions
from .latents import latent_path
from .manifest import Record, select
from .sources import SYNTHETIC
from .tercih import Preferred


def head(c: str, n: int) -> str:
    """İlk n cümle. Görselde duran yazı tariften düşmesin: kesilen yerde tırnak varsa dokunma."""
    parts = c.split(". ")
    return c if n >= len(parts) or '"' in ". ".join(parts[n:]) else ". ".join(parts[:n]).rstrip(".") + "."


def pick_caption(r: Record, rng: random.Random, dropout: float, english: float) -> str:
    """Aynı görsel her seferinde aynı cümleyle gelmesin: ezberlemeyi zorlaştırır."""
    if rng.random() < dropout:
        return ""
    if r.en and rng.random() < english:
        return rng.choice(r.en)
    c = rng.choice(r.tr)
    n = len(c.split(". "))
    return head(c, rng.randint(1, n - 1)) if n > 2 and rng.random() < 0.3 else c  # kısa istemlere de uysun


def pick_pair(r: Record, rng: random.Random, dropout: float, english: float) -> tuple[str, str]:
    """(öğrencinin tarifi, öğretmenin İngilizce tarifi). İkisi aynı şeyi anlatmalı: aynı sıradaki çeviri, aynı sayıda cümle."""
    if rng.random() < dropout:
        return "", ""
    i = rng.randrange(min(len(r.tr), len(r.en)))
    tr, en = r.tr[i], r.en[i]
    n = len(tr.split(". "))
    if n > 1 and n == len(en.split(". ")) and '"' not in tr + en and rng.random() < 0.5:
        k = rng.randint(1, n - 1)
        tr, en = head(tr, k), head(en, k)
    return (en if rng.random() < english else tr), en


def text_mask(boxes: list, width: int, height: int, size: tuple[int, int], ring: float = 0.0) -> torch.Tensor:
    """Yazının olduğu yer 1, gerisi 0; latent boyunda (H, W). `buckets.fit` ile aynı kırpma.

    `ring`: yazının hemen çevresinin değeri. Orada da hedef görseldir: tabelaya fazladan yazı eklenmesin.
    """
    w, h = size
    s = max(w / width, h / height)
    dx, dy = (max(w, round(width * s)) - w) // 2, (max(h, round(height * s)) - h) // 2
    m = Image.new("F", (w // 8, h // 8))
    d = ImageDraw.Draw(m)
    grow = [(1.4, 3.0, ring)] * (ring > 0) + [(1.12, 1.25, 1.0)]  # yazı: İ'nin noktası, ş'nin çengeli dışarıda kalmasın
    for gx, gy, v in grow:
        for q in boxes:
            p = [((x * width * s - dx) / 8, (y * height * s - dy) / 8) for x, y in q]
            cx, cy = sum(a for a, _ in p) / 4, sum(b for _, b in p) / 4
            d.polygon([(cx + gx * (a - cx), cy + gy * (b - cy)) for a, b in p], fill=v)
    return torch.from_numpy(np.array(m, dtype=np.float32))


def text_weight(mask: torch.Tensor, boost: float) -> torch.Tensor:
    """Yazının olduğu yere `boost` kat ağırlık, ortalaması 1."""
    a = 1 + (boost - 1) * mask
    return a / a.mean()


def reference(r: Record, cap: str) -> str:
    """Taban modele verilecek İngilizce tarif: öğrencininkiyle aynı ayrıntıda. Tariflerin ilki en uzunu, sonuncusu en kısasıdır."""
    if not r.en or cap in r.en or not cap:
        return cap
    i = r.tr.index(cap) if cap in r.tr else 0
    return r.en[i] if len(r.en) == len(r.tr) else r.en[0] if i < len(r.tr) - 1 else r.en[-1]


class LatentDataset(Dataset):
    def __init__(self, cfg: Config, split: str):
        self.cfg, self.split = cfg, split
        self.rows = [r for r in select(cfg.data) if r.split == split and latent_path(cfg, r.id).exists()]
        if cfg.data.min_score and split == "train":
            score = {x["id"]: x["begeni"] for x in map(json.loads, open(cfg.data.scores, encoding="utf-8"))}
            self.rows = [r for r in self.rows if r.source not in cfg.data.min_score or score.get(r.id, 0) >= cfg.data.min_score[r.source]]
        self.topic = [r.tr[0] if r.source in cfg.data.balance else "" for r in self.rows]
        if not self.rows:
            raise RuntimeError(f"{split} için hazır latent yok: önce `ebruli latents` çalıştırın")
        better, english = load_captions(cfg.data.captions), load_captions(cfg.data.english, "en")
        for r in self.rows:  # görsele özgü açıklama öne; "cezve fotoğrafı" kalıbından biri kısa istemler için kalır
            if r.id in better:
                r.tr = better[r.id] + r.tr[:1]
            r.en = r.en + english.get(r.id, [])
            if r.source in SYNTHETIC and any(t.count('"') != 2 for t in r.tr + r.en):
                raise ValueError(f"{r.id}: yazının tırnağı eksik: {r.tr + r.en}")
        self.boxes = {}
        if cfg.train.text_boost > 1 or cfg.train.anchor:
            self.boxes = {b["id"]: b["kutu"] for b in map(json.loads, open(cfg.data.boxes, encoding="utf-8")) if b.get("kutu")}
        self.textures = sorted(map(str, Path(cfg.data.textures).glob("*_diff.jpg"))) if cfg.data.harf else []
        if cfg.data.harf and not self.textures:
            raise RuntimeError(f"harf çiftleri için doku yok: {cfg.data.textures}")
        self.preferred = Preferred(cfg.data.tercih_dir, split) if cfg.data.tercih else None
        short = [json.loads(x) for x in open(cfg.data.kisa_file, encoding="utf-8")] if cfg.data.kisa else []
        n = min(200, len(short) // 10)  # baştakiler ölçüme ayrılır
        self.short = short[n:] if split == "train" else short[:n]
        self.sizes = [b for b in buckets(cfg.data.harf_size) if max(b) < 1.5 * min(b)]
        opts = buckets(cfg.data.resolution)
        self.bucket = [nearest(r.width, r.height, opts) for r in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, key: tuple[int, int]) -> dict:
        i, seed = key
        r, d = self.rows[i], self.cfg.data
        if self.split == "train" and (d.harf or d.tercih or d.kisa):
            u = random.Random(f"harf-{seed}").random()
            if u < d.harf:
                return self.letter_pair(random.Random(seed))
            if u < d.harf + d.tercih:
                return self.preferred(random.Random(seed))
            if u < d.harf + d.tercih + d.kisa:
                return self.short_pair(random.Random(seed))
        z = load_file(latent_path(self.cfg, r.id))["z"].float()
        val, rng, t = self.split == "val", random.Random(seed), self.cfg.train
        if r.source in t.distill and r.en:
            cap, ref = (r.tr[0], r.en[0]) if val else pick_pair(r, rng, d.caption_dropout, d.english_prob)
        else:
            cap = r.tr[0] if val else pick_caption(r, rng, d.caption_dropout, d.english_prob)
            # Boş istemde model tabandaki gibi kalsın: yoksa her görsel yazılı tabelaya ve stok fotoğrafa kayar
            ref = "" if t.distill and not cap else reference(r, cap) if t.anchor and not val else None
        box = self.boxes.get(r.id) if cap else None
        m = text_mask(box, r.width, r.height, self.bucket[i], 1 / t.text_boost if t.text_ring and not val else 0.0) if box else None
        if r.source in SYNTHETIC and (val or rng.random() < d.spell) and d.spell:
            cap = spell(cap)  # öğretmenin tarifi eksiz kalır: görselin gerisi değişmesin
        return {"z": z, "caption": cap, "ref": ref, "source": r.source, "mask": m}


    def short_pair(self, rng: random.Random) -> dict:
        """Yalnız metin; latentin boyu önemli, içi boş. Küçük harfle ve noktasız da gelir: kullanıcı öyle yazar."""
        r, d = rng.choice(self.short), self.cfg.data
        tr = r["tr"][0].replace("I", "ı").replace("İ", "i").lower() + r["tr"][1:] if rng.random() < 0.3 else r["tr"]
        w, h = rng.choice([(1024, 1024)] * 2 + [(1152, 896), (896, 1152)])
        scale = (d.resolution if rng.random() < 0.2 else d.kisa_size) / 1024
        return {"z": torch.zeros(16, int(h * scale) // 16 * 2, int(w * scale) // 16 * 2), "caption": tr, "ref": r["en"], "source": "kisa", "mask": None}

    def letter_pair(self, rng: random.Random) -> dict:
        """Latent yerine piksel verir ("z" 3 kanallı): VAE'den eğitim sırasında, GPU'da geçer."""
        from .harf import pair

        d, t = self.cfg.data, self.cfg.train
        e = pair(rng, self.textures, d.english_prob, self.sizes)
        if t.text_ring:  # yazının çevresi: kutuların biraz dışı
            m = torch.nn.functional.max_pool2d(e["mask"][None, None], 13, 1, 6)[0, 0]
            e["mask"] = torch.maximum(e["mask"], m / t.text_boost)
        if rng.random() < d.spell:
            e["caption"], e["neg"] = spell(e["caption"]), spell(e["neg"])
        return e


class BucketSampler(Sampler):
    """Her yığın tek kovadan. Kaynak ağırlığı küçük ama önemli kaynakları (Türk kültürü, yazı) öne çıkarır.

    Adım numarasından türetilir: eğitim `start` adımından sürdürülünce aynı sıra devam eder.
    """

    def __init__(self, ds: LatentDataset, batch: int, batches: int, seed: int, start: int = 0):
        self.ds, self.batch, self.batches, self.seed, self.start = ds, batch, batches, seed, start
        size: dict[tuple[str, str], int] = defaultdict(int)
        for r, k in zip(ds.rows, ds.topic, strict=True):
            size[r.source, k] += 1
        count: dict[str, float] = defaultdict(float)
        for (src, _), n in size.items():
            count[src] += n**0.5 if src in ds.cfg.data.balance else n
        w = ds.cfg.data.weights
        self.members: dict[tuple[int, int], list[int]] = defaultdict(list)
        self.cum: dict[tuple[int, int], list[float]] = defaultdict(list)
        for i, (r, b) in enumerate(zip(ds.rows, ds.bucket, strict=True)):
            # weights verildiyse kaynağın toplam payıdır; verilmediyse örnekler eşittir
            p = w.get(r.source, 1.0) / count[r.source] if w else 1.0
            if w and r.source in ds.cfg.data.balance:
                p *= size[r.source, ds.topic[i]] ** -0.5
            self.members[b].append(i)
            self.cum[b].append((self.cum[b][-1] if self.cum[b] else 0.0) + p)
        self.keys = sorted(self.members)
        self.key_w = [self.cum[k][-1] for k in self.keys]

    def __len__(self) -> int:
        return self.batches - self.start

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        for step in range(self.start, self.batches):
            rng = random.Random(f"{self.seed}-{step}")
            b = rng.choices(self.keys, self.key_w)[0]
            idx = rng.choices(self.members[b], cum_weights=self.cum[b], k=self.batch)
            yield [(i, rng.getrandbits(48)) for i in idx]


def collate(items: list[dict]) -> dict:
    return {"z": torch.stack([x["z"] for x in items]), **{k: [x.get(k) for x in items] for k in ("caption", "neg", "ref", "source", "mask", "diff", "worse")}}
