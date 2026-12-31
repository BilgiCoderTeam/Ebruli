"""YAML ayarı → denetlenmiş dataclass. Bilinmeyen anahtar hata verir: yazım yanlışı sessizce geçmesin."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_type_hints

import yaml


@dataclass
class ModelCfg:
    id: str = "Tongyi-MAI/Z-Image"
    revision: str = "04cc4abb7c5069926f75c9bfde9ef43d49423021"  # ağırlıklar değişirse sonuç karşılaştırılamaz


@dataclass
class DataCfg:
    root: str = "data"
    manifest: str = "data/manifest.jsonl"
    captions: str = "data/captions.jsonl"  # sonradan yazılan açıklamalar (caption.py); yoksa manifest'tekiler
    cache: str = "data/latents"
    resolution: int = 1024  # bucket alanı: resolution²
    min_side: int = 512
    max_tokens: int = 512
    caption_dropout: float = 0.1  # koşulsuz örnek: CFG için gerekli, ezberlemeyi de azaltır
    english_prob: float = 0.15  # İngilizceyi unutmasın
    weights: dict[str, float] = field(default_factory=dict)  # kaynak → örnekleme ağırlığı
    commercial_only: bool = False
    num_workers: int = 3
    prefetch_factor: int = 2  # worker başına ön yüklenen yığın sayısı


@dataclass
class LoraCfg:
    rank: int = 64
    alpha: int = 64
    dropout: float = 0.05
    targets: list[str] = field(
        default_factory=lambda: ["to_q", "to_k", "to_v", "to_out.0", "w1", "w2", "w3"]
    )


@dataclass
class TrainCfg:
    output: str = "outputs/lora"
    seed: int = 42
    steps: int = 20_000
    batch_size: int = 8  # adım başına görsel; GPU'dan tek tek geçer (train.py), belleği artırmaz
    init_from: str = ""  # önceki aşamanın LoRA klasörü (ör. 768 px'ten 1024 px'e geçiş)
    lr: float = 1e-4
    min_lr_ratio: float = 0.05  # cosine düşüşün taban oranı
    warmup: int = 500
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    max_consecutive_nonfinite: int = 10  # üst üste NaN/Inf gradyan sınırı
    timestep_sampling: str = "uniform"  # uniform | logit_normal
    shift: float | None = None  # None: modelin scheduler ayarı (Z-Image: 6.0)
    compile: bool = True  # False: derlemeden, tam gradient checkpointing ile (yavaş, az bellek)
    memory_budget: float = 0.4  # derleyicinin saklayacağı ara sonuç payı; 1 = en hızlı, en çok bellek
    cudnn_benchmark: bool = True  # sabit/kova boyutlarında cuDNN hızlandırması
    text_cache_size: int = 256  # sık tekrar eden istemler için LRU metin gömme önbelleği (0: kapalı)
    optimizer: str = "adamw8bit"  # adamw8bit | adamw
    ema_decay: float = 0.999
    ema_loss_decay: float = 0.95  # loglanan kayıp için hareketli ortalama katsayısı
    log_every: int = 20
    val_every: int = 500
    val_samples: int = 256
    save_every: int = 1000
    keep_checkpoints: int = 3
    patience: int = 6  # doğrulama kaybı bu kadar ölçüm iyileşmezse dur


@dataclass
class Config:
    model: ModelCfg = field(default_factory=ModelCfg)
    data: DataCfg = field(default_factory=DataCfg)
    lora: LoraCfg = field(default_factory=LoraCfg)
    train: TrainCfg = field(default_factory=TrainCfg)

    def check(self) -> Config:
        d, t = self.data, self.train
        if d.resolution % 64 or not 256 <= d.resolution <= 2048:
            raise ValueError("data.resolution 256-2048 arasında ve 64'ün katı olmalı")
        if not 0 <= d.caption_dropout < 1 or not 0 <= d.english_prob <= 1:
            raise ValueError("caption_dropout ve english_prob 0-1 arasında olmalı")
        if t.timestep_sampling not in ("uniform", "logit_normal"):
            raise ValueError("timestep_sampling: uniform | logit_normal")
        if t.optimizer not in ("adamw8bit", "adamw"):
            raise ValueError("optimizer: adamw8bit | adamw")
        if not 0 <= t.memory_budget <= 1:
            raise ValueError("memory_budget 0-1 arasında olmalı")
        if min(t.batch_size, t.steps, self.lora.rank) < 1:
            raise ValueError("batch_size, steps ve rank en az 1 olmalı")
        if d.prefetch_factor < 1:
            raise ValueError("data.prefetch_factor en az 1 olmalı")
        if not 0 <= t.min_lr_ratio <= 1:
            raise ValueError("min_lr_ratio 0-1 arasında olmalı")
        if t.warmup < 0:
            raise ValueError("warmup negatif olamaz")
        if t.max_consecutive_nonfinite < 1:
            raise ValueError("max_consecutive_nonfinite en az 1 olmalı")
        if t.text_cache_size < 0:
            raise ValueError("text_cache_size negatif olamaz")
        if not 0 <= t.ema_loss_decay < 1:
            raise ValueError("ema_loss_decay 0-1 arasında olmalı")
        if t.keep_checkpoints < 0:
            raise ValueError("keep_checkpoints negatif olamaz")
        return self


def _build(cls: type, raw: dict[str, Any], path: str = "") -> Any:
    hints = get_type_hints(cls)
    unknown = set(raw) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"bilinmeyen ayar: {', '.join(path + k for k in sorted(unknown))}")
    out = {}
    for k, v in raw.items():
        out[k] = _build(hints[k], v or {}, f"{path}{k}.") if is_dataclass(hints[k]) else v
    return cls(**out)


def load(path: str | Path) -> Config:
    return _build(Config, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}).check()
