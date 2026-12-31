"""Görselleri bir kez VAE'den geçirip diske yazar: eğitimde VAE'ye yer ve zaman harcanmaz."""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors.torch import save_file
from tqdm import tqdm

from ..config import Config
from .buckets import buckets, fit, nearest
from .manifest import Record, read


def latent_path(cfg: Config, rid: str) -> Path:
    import hashlib

    h = hashlib.sha256(rid.encode()).hexdigest()
    return Path(cfg.data.cache) / str(cfg.data.resolution) / h[:2] / f"{h[:24]}.safetensors"


def load_pixels(path: Path, size: tuple[int, int]) -> torch.Tensor:
    with Image.open(path) as im:
        a = np.asarray(fit(im.convert("RGB"), size), dtype=np.float32)
    return torch.from_numpy(a / 127.5 - 1).permute(2, 0, 1)


def build(cfg: Config, batch: int = 4, min_free_gb: float = 5) -> int:
    from ..model import encode_image, load_vae

    opts = buckets(cfg.data.resolution)
    todo: dict[tuple[int, int], list[Record]] = defaultdict(list)
    for r in read(cfg.data.manifest):
        if not latent_path(cfg, r.id).exists():
            todo[nearest(r.width, r.height, opts)].append(r)
    total = sum(map(len, todo.values()))
    if not total:
        return 0
    cache_dir = Path(cfg.data.cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    vae, done = load_vae(cfg.model), 0
    with ThreadPoolExecutor(4) as pool, tqdm(total=total, desc="latent") as bar:
        for size, rs in todo.items():
            for i in range(0, len(rs), batch):
                if i % 200 == 0 and shutil.disk_usage(cache_dir).free < min_free_gb * 1e9:
                    raise RuntimeError("disk dolmak üzere; hedefi küçültün ya da çözünürlüğü düşürün")
                part = rs[i : i + batch]
                px = torch.stack(list(pool.map(lambda r, s=size: load_pixels(Path(cfg.data.root) / r.image, s), part)))
                if torch.cuda.is_available():
                    px = px.pin_memory()
                for r, z in zip(part, encode_image(vae, px).half().cpu(), strict=True):
                    p = latent_path(cfg, r.id)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    tmp = p.with_suffix(".tmp")
                    save_file({"z": z.contiguous()}, tmp, metadata={"id": json.dumps(r.id)})
                    tmp.rename(p)  # yarım dosya kalmasın
                done += len(part)
                bar.update(len(part))
    return done
